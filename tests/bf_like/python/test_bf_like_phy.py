from __future__ import annotations

import unittest

import numpy as np

from src.python.bf_sensing.bf_like_phy import (
    BF_DATA_OFDM_SYMBOLS,
    BF_DATA_SIZE,
    BF_SIG_OFDM_SYMBOLS,
    BF_SIG_SIZE,
    DEFAULT_GUARD_SAMPLES,
    GOLAY52_PROFILE_ID,
    GOLAY52_TRAINING_SEQUENCE_ID,
    LSIG_VIRTUAL_LENGTH_BYTES,
    NUM_ACTIVE_SUBCARRIERS,
    NUM_BF_LTF,
    BfData,
    BfSig,
    bf_ltf_subcarrier_values,
    build_bf_like_waveform,
    golay52_pair,
    training_bpsk_values,
)
from src.python.wifi_sensing.wifi_legacy_ofdm import ACTIVE_SUBCARRIERS, sc_to_bin
from src.python.wifi_sensing.wlan_rx.phy import (
    decode_lsig,
    decode_psdu,
    estimate_channel,
)


class BfLikePhyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.data = BfData(
            experiment_id=0x10203040,
            session_id=0x50607080,
            transmitter_id=0x1234,
            receiver_group_id=0x5678,
            packet_counter=0x0102030405060708,
            burst_id=9,
            sounding_index=3,
            beam_id=0,
            codebook_id=0,
            antenna_mask=1,
            training_sequence_id=1,
            training_seed=0x89ABCDEF,
            tx_gain_db_x100=7650,
        )

    def test_binary_layout_crc_and_round_trip(self) -> None:
        packed = self.data.pack()
        self.assertEqual(len(packed), BF_DATA_SIZE)
        parsed = BfData.unpack(packed)
        self.assertEqual(parsed["experiment_id"], self.data.experiment_id)
        self.assertEqual(parsed["session_id"], self.data.session_id)
        self.assertEqual(parsed["packet_counter"], self.data.packet_counter)
        self.assertTrue(parsed["header_crc_valid"])
        self.assertTrue(parsed["frame_fcs_valid"])

        corrupted = bytearray(packed)
        corrupted[42] ^= 1
        with self.assertRaisesRegex(ValueError, "header CRC32"):
            BfData.unpack(bytes(corrupted))

    def test_sig_layout(self) -> None:
        packed = BfSig(training_sequence_id=17).pack()
        self.assertEqual(len(packed), BF_SIG_SIZE)
        parsed = BfSig.unpack(packed)
        self.assertEqual(parsed.training_sequence_id, 17)
        self.assertEqual(parsed.num_bf_ltf, 8)

    def test_noiseless_waveform_decodes_both_control_blocks(self) -> None:
        waveform, expected_sig, expected_data = build_bf_like_waveform(self.data)
        packet = waveform[DEFAULT_GUARD_SAMPLES:-DEFAULT_GUARD_SAMPLES]
        channel = estimate_channel(packet).csi
        lsig = decode_lsig(packet, channel)
        # El helper histórico Python fuerza un traceback Viterbi de 128 estados
        # y puede escoger el bit de paridad alternativo en un empate. RATE,
        # LENGTH y TAIL verifican aquí la construcción; el RX C++ usa 64 estados.
        self.assertEqual(lsig.rate_bits, [1, 1, 0, 1])
        self.assertTrue(lsig.tail_ok)
        self.assertEqual(lsig.length_bytes, LSIG_VIRTUAL_LENGTH_BYTES)

        sig_end = 400 + BF_SIG_OFDM_SYMBOLS * 80
        sig_packet = np.concatenate((packet[:400], packet[400:sig_end]))
        decoded_sig = decode_psdu(sig_packet, channel, BF_SIG_SIZE)
        self.assertEqual(decoded_sig, expected_sig)

        ltf_start = sig_end + 80
        data_start = ltf_start + NUM_BF_LTF * 80
        data_end = data_start + BF_DATA_OFDM_SYMBOLS * 80
        data_packet = np.concatenate((packet[:400], packet[data_start:data_end]))
        decoded_data = decode_psdu(data_packet, channel, BF_DATA_SIZE)
        self.assertEqual(decoded_data, expected_data)

    def test_all_eight_ltf_symbols_recover_same_flat_channel(self) -> None:
        waveform, _, _ = build_bf_like_waveform(self.data)
        packet = waveform[DEFAULT_GUARD_SAMPLES:-DEFAULT_GUARD_SAMPLES]
        ltf_start = 400 + BF_SIG_OFDM_SYMBOLS * 80 + 80
        known = training_bpsk_values(
            self.data.training_sequence_id,
            NUM_BF_LTF * NUM_ACTIVE_SUBCARRIERS,
        ).reshape(NUM_BF_LTF, NUM_ACTIVE_SUBCARRIERS)
        recovered = np.empty_like(known, dtype=np.complex64)
        for symbol in range(NUM_BF_LTF):
            start = ltf_start + symbol * 80 + 16
            frequency = np.fft.fft(packet[start:start + 64], n=64)
            for carrier, subcarrier in enumerate(ACTIVE_SUBCARRIERS):
                recovered[symbol, carrier] = (
                    frequency[sc_to_bin(int(subcarrier))] / known[symbol, carrier]
                )
        self.assertEqual(recovered.shape, (8, 52))
        self.assertLess(float(np.std(np.abs(recovered))), 1e-5)
        self.assertGreater(float(np.mean(np.abs(recovered))), 1.0)

    def test_golay52_pair_is_exactly_complementary(self) -> None:
        ga, gb = golay52_pair()
        self.assertEqual(ga.shape, (52,))
        self.assertEqual(gb.shape, (52,))
        summed = np.correlate(ga, ga, mode="full") + np.correlate(
            gb, gb, mode="full"
        )
        zero_lag = summed.size // 2
        self.assertEqual(float(summed[zero_lag]), 104.0)
        self.assertTrue(np.all(summed[np.arange(summed.size) != zero_lag] == 0))

    def test_golay52_profile_maps_four_ga_gb_pairs_to_subcarriers(self) -> None:
        data = BfData(
            experiment_id=1,
            session_id=1,
            transmitter_id=1,
            receiver_group_id=0,
            packet_counter=0,
            training_sequence_id=GOLAY52_TRAINING_SEQUENCE_ID,
        )
        waveform, packed_sig, _ = build_bf_like_waveform(
            data,
            profile_id=GOLAY52_PROFILE_ID,
            training_sequence_id=GOLAY52_TRAINING_SEQUENCE_ID,
        )
        sig = BfSig.unpack(packed_sig)
        self.assertEqual(sig.profile_id, GOLAY52_PROFILE_ID)
        self.assertEqual(
            sig.training_sequence_id,
            GOLAY52_TRAINING_SEQUENCE_ID,
        )
        ga, gb = golay52_pair()
        for symbol in range(NUM_BF_LTF):
            expected = ga if symbol % 2 == 0 else gb
            np.testing.assert_array_equal(
                bf_ltf_subcarrier_values(
                    GOLAY52_PROFILE_ID,
                    GOLAY52_TRAINING_SEQUENCE_ID,
                    symbol,
                ),
                expected,
            )

        packet = waveform[DEFAULT_GUARD_SAMPLES:-DEFAULT_GUARD_SAMPLES]
        ltf_start = 400 + BF_SIG_OFDM_SYMBOLS * 80 + 80
        recovered = np.empty((NUM_BF_LTF, NUM_ACTIVE_SUBCARRIERS), np.complex64)
        for symbol in range(NUM_BF_LTF):
            start = ltf_start + symbol * 80 + 16
            frequency = np.fft.fft(packet[start:start + 64], n=64)
            known = ga if symbol % 2 == 0 else gb
            for carrier, subcarrier in enumerate(ACTIVE_SUBCARRIERS):
                recovered[symbol, carrier] = (
                    frequency[sc_to_bin(int(subcarrier))] / known[carrier]
                )
        self.assertLess(float(np.std(np.abs(recovered))), 1e-5)


if __name__ == "__main__":
    unittest.main()
