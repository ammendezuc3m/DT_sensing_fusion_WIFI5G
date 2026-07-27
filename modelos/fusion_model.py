#!/usr/bin/env python3
"""Modelo multi-encoder para clasificar una pareja beacon WiFi + SSB 5G.

La entrada conserva la estructura física de cada modalidad:

* WiFi: 52 coeficientes CSI complejos.
* 5G: rejilla SSB recibida de 240 subportadoras x 4 símbolos OFDM.

El módulo no presupone que ``rxGridSSB`` sea una estimación de canal. Cuando el
RX produzca H=Y/X, la misma interfaz acepta esa rejilla sin cambiar el modelo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _ssb_resource_mask(device: torch.device, dtype: torch.dtype) -> Tensor:
    """Máscara estructural de los RE ocupados por un SSB de 240 x 4."""
    mask = torch.zeros((240, 4), device=device, dtype=dtype)
    mask[56:183, 0] = 1.0  # PSS
    mask[:, 1] = 1.0  # PBCH y PBCH-DMRS
    mask[:48, 2] = 1.0
    mask[56:183, 2] = 1.0  # SSS y PBCH central
    mask[192:, 2] = 1.0
    mask[:, 3] = 1.0
    return mask


def _complex_channels(
    values: Tensor,
    spatial_dims: tuple[int, ...],
    *,
    detrend_phase: bool = False,
    per_symbol_phase: bool = False,
) -> Tensor:
    """Convierte CSI complejo en canales invariantes a ganancia y fase espuria."""
    real = values[..., 0]
    imag = values[..., 1]
    magnitude = torch.sqrt(real.square() + imag.square()).clamp_min(1e-7)

    unit = torch.complex(real, imag) / magnitude
    if detrend_phase:
        # El error de timing introduce una pendiente de fase aproximadamente
        # lineal con la subportadora. Se estima mediante el cociente complejo
        # entre subportadoras contiguas y se elimina antes de aprender.
        adjacent = unit[:, 1:] * unit[:, :-1].conj()
        reduce_dims = tuple(range(1, adjacent.ndim))
        slope = adjacent.mean(dim=reduce_dims)
        slope_angle = torch.atan2(slope.imag, slope.real)
        frequency_index = torch.arange(
            unit.shape[1], device=unit.device, dtype=real.dtype
        )
        phase_shape = (
            unit.shape[0],
            unit.shape[1],
        ) + (1,) * (unit.ndim - 2)
        correction = torch.exp(
            -1j * slope_angle[:, None] * frequency_index[None]
        ).reshape(phase_shape)
        unit = unit * correction

    # WiFi elimina una fase común por trama. Para H_SSB, la variante robusta
    # elimina además el offset común de cada símbolo OFDM, que depende del CFO
    # residual y del instante de arranque, no de la geometría espacial.
    reference_dims = (1,) if per_symbol_phase else spatial_dims
    reference = unit.sum(dim=reference_dims, keepdim=True)
    reference = reference / reference.abs().clamp_min(1e-7)
    unit = unit * reference.conj()
    unit_real = unit.real
    unit_imag = unit.imag

    log_magnitude = torch.log1p(magnitude)
    mean = log_magnitude.mean(dim=spatial_dims, keepdim=True)
    std = log_magnitude.std(dim=spatial_dims, keepdim=True).clamp_min(1e-4)
    log_magnitude = (log_magnitude - mean) / std
    return torch.stack((log_magnitude, unit_real, unit_imag), dim=1)


class ResidualConv1d(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(width, width, kernel_size=5, padding=2, groups=width),
            nn.Conv1d(width, width, kernel_size=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class WifiEncoder(nn.Module):
    def __init__(
        self,
        width: int = 96,
        dropout: float = 0.18,
        phase_detrend: bool = False,
    ) -> None:
        super().__init__()
        self.phase_detrend = phase_detrend
        self.stem = nn.Sequential(
            nn.Conv1d(3, width, kernel_size=7, padding=3),
            nn.GroupNorm(8, width),
            nn.GELU(),
            ResidualConv1d(width, dropout),
            ResidualConv1d(width, dropout),
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.randn(1, 53, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=4,
            dim_feedforward=width * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(width)

    def forward(self, wifi: Tensor) -> Tensor:
        if wifi.ndim != 3 or wifi.shape[1:] != (52, 2):
            raise ValueError(f"WiFi debe tener forma [B,52,2], recibida {wifi.shape}")
        x = self.stem(
            _complex_channels(
                wifi,
                spatial_dims=(1,),
                detrend_phase=self.phase_detrend,
            )
        )
        x = x.transpose(1, 2)
        cls = self.cls.expand(x.shape[0], -1, -1)
        x = torch.cat((cls, x), dim=1) + self.position
        return self.norm(self.transformer(x)[:, 0])


class ResidualConv2d(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=3, padding=1, groups=width),
            nn.Conv2d(width, width, kernel_size=1),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.block(x)


class FiveGEncoder(nn.Module):
    def __init__(
        self,
        width: int = 96,
        dropout: float = 0.18,
        phase_detrend: bool = False,
    ) -> None:
        super().__init__()
        self.phase_detrend = phase_detrend
        self.stem = nn.Sequential(
            nn.Conv2d(4, 48, kernel_size=(7, 3), padding=(3, 1)),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            ResidualConv2d(48, dropout),
        )
        self.patch = nn.Conv2d(
            48, width, kernel_size=(8, 2), stride=(4, 2), padding=(2, 0)
        )
        # La convolución produce 60 x 2 tokens para una rejilla 240 x 4.
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.randn(1, 121, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=4,
            dim_feedforward=width * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.norm = nn.LayerNorm(width)

    def forward(self, fiveg: Tensor) -> Tensor:
        if fiveg.ndim != 4 or fiveg.shape[1:] != (240, 4, 2):
            raise ValueError(f"5G debe tener forma [B,240,4,2], recibida {fiveg.shape}")
        channels = _complex_channels(
            fiveg,
            spatial_dims=(1, 2),
            detrend_phase=self.phase_detrend,
            per_symbol_phase=self.phase_detrend,
        )
        mask = _ssb_resource_mask(fiveg.device, fiveg.dtype)
        mask = mask[None, None].expand(fiveg.shape[0], -1, -1, -1)
        x = torch.cat((channels, mask), dim=1)
        x = self.patch(self.stem(x)).flatten(2).transpose(1, 2)
        cls = self.cls.expand(x.shape[0], -1, -1)
        x = torch.cat((cls, x), dim=1) + self.position[:, : x.shape[1] + 1]
        return self.norm(self.transformer(x)[:, 0])


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, strength: float) -> Tensor:
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        return -ctx.strength * grad_output, None


@dataclass(frozen=True)
class FusionConfig:
    num_classes: int = 6
    width: int = 96
    dropout: float = 0.18
    modality_dropout: float = 0.10
    quality_features: int = 8
    num_domains: int = 0
    use_quality_metadata: bool = True
    phase_detrend: bool = False


class WifiFiveGFusionModel(nn.Module):
    """Dos encoders estructurales y fusión por atención con fiabilidad."""

    def __init__(self, config: FusionConfig) -> None:
        super().__init__()
        self.config = config
        width = config.width
        self.wifi_encoder = WifiEncoder(
            width, config.dropout, config.phase_detrend
        )
        self.fiveg_encoder = FiveGEncoder(
            width, config.dropout, config.phase_detrend
        )

        if config.use_quality_metadata:
            self.quality_encoder: nn.Module | None = nn.Sequential(
                nn.LayerNorm(config.quality_features + 3),
                nn.Linear(config.quality_features + 3, width),
                nn.GELU(),
                nn.Dropout(config.dropout),
            )
            self.reliability: nn.Module | None = nn.Sequential(
                nn.Linear(config.quality_features + 3, 32),
                nn.GELU(),
                nn.Linear(32, 2),
                nn.Sigmoid(),
            )
            fusion_tokens = 4
        else:
            # En modo espacial estricto no se crean módulos que puedan aprender
            # CFO, potencia, SNR, timing, delta temporal o disponibilidad.
            self.quality_encoder = None
            self.reliability = None
            fusion_tokens = 3
        self.fusion_cls = nn.Parameter(torch.zeros(1, 1, width))
        self.modality_embedding = nn.Parameter(
            torch.randn(1, fusion_tokens, width) * 0.02
        )
        fusion_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=4,
            dim_feedforward=width * 2,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(fusion_layer, num_layers=2)
        self.fusion_norm = nn.LayerNorm(width)

        def classifier(output_size: int) -> nn.Sequential:
            return nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, 64),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(64, output_size),
            )

        self.classifier = classifier(config.num_classes)
        self.wifi_classifier = classifier(config.num_classes)
        self.fiveg_classifier = classifier(config.num_classes)
        self.coordinate_head = classifier(2)
        self.projection_head = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, 64)
        )
        self.domain_head = (
            classifier(config.num_domains) if config.num_domains > 1 else None
        )

    def _apply_modality_dropout(self, available: Tensor) -> Tensor:
        if not self.training or self.config.modality_dropout <= 0:
            return available
        keep = (
            torch.rand_like(available) >= self.config.modality_dropout
        ).to(available.dtype)
        keep = keep * available
        # Nunca eliminar ambas modalidades de una muestra.
        both_missing = keep.sum(dim=1) == 0
        if both_missing.any():
            preferred = available[both_missing].argmax(dim=1)
            keep[both_missing, preferred] = 1.0
        return keep

    def forward(
        self,
        wifi: Tensor,
        fiveg: Tensor,
        quality: Tensor,
        delta_t_ms: Tensor,
        available: Tensor | None = None,
        domain_strength: float = 0.0,
    ) -> dict[str, Tensor]:
        batch = wifi.shape[0]
        if available is None:
            available = torch.ones((batch, 2), device=wifi.device, dtype=wifi.dtype)
        available = self._apply_modality_dropout(available)
        wifi_embedding = self.wifi_encoder(wifi)
        fiveg_embedding = self.fiveg_encoder(fiveg)
        if self.config.use_quality_metadata:
            delta = torch.sign(delta_t_ms) * torch.log1p(delta_t_ms.abs())
            fusion_metadata = torch.cat(
                (quality, delta[:, None], available), dim=1
            )
            assert self.reliability is not None
            gates = self.reliability(fusion_metadata) * available
        else:
            gates = available
        wifi_embedding = wifi_embedding * gates[:, 0:1]
        fiveg_embedding = fiveg_embedding * gates[:, 1:2]

        cls = self.fusion_cls.expand(batch, -1, -1)
        token_parts = [
            cls,
            wifi_embedding[:, None],
            fiveg_embedding[:, None],
        ]
        if self.config.use_quality_metadata:
            assert self.quality_encoder is not None
            token_parts.append(
                self.quality_encoder(fusion_metadata)[:, None]
            )
        tokens = torch.cat(token_parts, dim=1)
        fused = self.fusion_norm(
            self.fusion(tokens + self.modality_embedding)[:, 0]
        )
        outputs = {
            "logits": self.classifier(fused),
            "wifi_logits": self.wifi_classifier(wifi_embedding),
            "fiveg_logits": self.fiveg_classifier(fiveg_embedding),
            "coordinates": self.coordinate_head(fused),
            "embedding": F.normalize(self.projection_head(fused), dim=1),
            "reliability": gates,
        }
        if self.domain_head is not None:
            reversed_embedding = GradientReversal.apply(fused, domain_strength)
            outputs["domain_logits"] = self.domain_head(reversed_embedding)
        return outputs


def supervised_contrastive_loss(
    embeddings: Tensor, labels: Tensor, temperature: float = 0.12
) -> Tensor:
    """SupCon para un embedding por muestra; ignora anclas sin positivo."""
    logits = embeddings @ embeddings.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    self_mask = torch.eye(labels.numel(), device=labels.device, dtype=torch.bool)
    positive = labels[:, None].eq(labels[None, :]) & ~self_mask
    exp_logits = torch.exp(logits) * ~self_mask
    log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-9))
    valid = positive.sum(dim=1) > 0
    if not valid.any():
        return embeddings.sum() * 0.0
    mean_log_prob = (positive * log_prob).sum(dim=1) / positive.sum(dim=1).clamp_min(1)
    return -mean_log_prob[valid].mean()


def compute_fusion_loss(
    outputs: dict[str, Tensor],
    labels: Tensor,
    target_coordinates: Tensor,
    occupied: Tensor,
    domain_labels: Tensor | None = None,
    label_smoothing: float = 0.05,
    auxiliary_weight: float = 0.20,
    coordinate_weight: float = 0.10,
    contrastive_weight: float = 0.08,
    domain_weight: float = 0.05,
    class_weights: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    main = F.cross_entropy(
        outputs["logits"],
        labels,
        weight=class_weights,
        label_smoothing=label_smoothing,
    )
    auxiliary = 0.5 * (
        F.cross_entropy(outputs["wifi_logits"], labels, weight=class_weights)
        + F.cross_entropy(outputs["fiveg_logits"], labels, weight=class_weights)
    )
    if occupied.any():
        coordinates = F.smooth_l1_loss(
            outputs["coordinates"][occupied], target_coordinates[occupied]
        )
    else:
        coordinates = outputs["coordinates"].sum() * 0.0
    contrastive = supervised_contrastive_loss(outputs["embedding"], labels)
    domain = main.new_zeros(())
    if (
        domain_labels is not None
        and "domain_logits" in outputs
        and (domain_labels >= 0).any()
    ):
        domain = F.cross_entropy(
            outputs["domain_logits"][domain_labels >= 0],
            domain_labels[domain_labels >= 0],
        )
    total = (
        main
        + auxiliary_weight * auxiliary
        + coordinate_weight * coordinates
        + contrastive_weight * contrastive
        + domain_weight * domain
    )
    parts = {
        "total": total.detach(),
        "classification": main.detach(),
        "auxiliary": auxiliary.detach(),
        "coordinates": coordinates.detach(),
        "contrastive": contrastive.detach(),
        "domain": domain.detach(),
    }
    return total, parts
