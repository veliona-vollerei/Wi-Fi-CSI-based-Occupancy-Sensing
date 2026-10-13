"""Run: py -3.12 scripts/test_csi_viewer.py (read-only real-data smoke tests)."""
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from streamlit.testing.v1 import AppTest
import csi_viewer as viewer

ROOT = Path(__file__).resolve().parents[1]


def raw_hashes():
    hashes = {}
    for directory in viewer.SESSIONS.values():
        for path in sorted((ROOT / "raw" / directory).rglob("*")):
            if path.is_file():
                with path.open("rb") as handle:
                    hashes[str(path)] = hashlib.file_digest(handle, "sha256").hexdigest()
    return hashes


def datagram(length=384):
    header = bytearray(20)
    header[:4] = bytes.fromhex("010011c5")
    header[4] = 1
    header[16], header[17] = 207, 160
    payload = bytes([128, 127, 3, 4]) * (length // 4)
    return base64.b64encode(header + payload).decode()


class DecoderTests(unittest.TestCase):
    def test_header_signed_and_overflow(self):
        _, length, rssi, noise = viewer.decode_datagram(datagram())
        self.assertEqual((length, rssi, noise), (384, -49, -96))
        values = viewer.amplitude(datagram(), 384)
        self.assertEqual(values.shape, (192,))
        self.assertAlmostEqual(float(values[0]), float(np.hypot(128, 127)), places=4)
        self.assertEqual(float(values[1]), 5.0)

    def test_node_byte_is_not_version(self):
        raw = bytearray(base64.b64decode(datagram()))
        raw[4] = 2
        self.assertEqual(viewer.decode_datagram(base64.b64encode(raw).decode())[1], 384)

    def test_lengths_remain_separate(self):
        for length in viewer.LENGTHS:
            self.assertEqual(viewer.amplitude(datagram(length), length).shape, (length // 2,))
        with self.assertRaises(ValueError):
            viewer.amplitude(datagram(128), 384)
        for bad in ["!!!!", base64.b64encode(b"short").decode(), datagram(132)]:
            with self.assertRaises(ValueError):
                viewer.decode_datagram(bad)

    def test_window_boundaries_sampling_and_invalid_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixture.jsonl"
            with path.open("w", encoding="utf-8") as handle:
                for i in range(20):
                    handle.write(json.dumps({"packet_type": "csi", "receiver_run_id": "run",
                                             "host_rx_monotonic_ns": i * 1_000_000_000,
                                             "datagram_b64": datagram(384 if i % 2 == 0 else 128)}) + "\n")
                handle.write("not json\n")
            frame, diag = viewer.read_index(str(path), viewer.fingerprint(path))
            self.assertEqual(diag["invalid"], 1)
            frame["t"] = frame.ns / 1e9
            times, values, total = viewer.window_amplitudes(path, frame, 384, 2, 10, 3)
            self.assertEqual(total, 5)
            np.testing.assert_array_equal(times, [2, 6, 10])
            self.assertEqual(values.shape, (3, 192))
            self.assertTrue(values.nbytes <= 3 * 192 * 4)
            _, empty, total = viewer.window_amplitudes(path, frame, 256, 0, 10, 3)
            self.assertEqual((empty.shape, total), ((0, 128), 0))
            with self.assertRaises(ValueError):
                viewer.window_amplitudes(path, frame, 384, 0, 61, 3)

    def test_zero_packet_bins_and_partial_bin(self):
        import pandas as pd
        frame = pd.DataFrame({"t": [0.1, 2.1], "rssi": [-49, -50], "noise": [-96, -96]})
        summary = viewer.time_summary(frame, 2.5, 1)
        np.testing.assert_array_equal(summary["packets/s"], [1, 0, 2])


class RealDataTests(unittest.TestCase):
    def test_all_sources(self):
        for session in viewer.SESSIONS:
            for node in [1, 2]:
                path = viewer.source_path(session, node)
                frame, diag = viewer.read_index(str(path), viewer.fingerprint(path))
                self.assertGreater(len(frame), 0)
                self.assertEqual(diag["invalid"], 0)
                self.assertEqual(diag["metadata_mismatch"], 0)
                for run in frame.run.unique():
                    selected, duration = viewer.scoped(frame, viewer.metadata(path), run, True)
                    self.assertGreater(len(selected), 0)
                    self.assertTrue((selected.t >= 0).all())
                    self.assertTrue((selected.t < duration).all())
                    for length in viewer.LENGTHS:
                        matches = selected.loc[selected.length == length]
                        self.assertGreater(len(matches), 0)
                        start = float(matches.t.iloc[0])
                        times, matrix, total = viewer.window_amplitudes(path, selected, length, start, 10, 25)
                        self.assertGreater(total, 0)
                        self.assertEqual(matrix.shape[1], length // 2)
                        self.assertLessEqual(len(matrix), 25)
                        self.assertTrue(np.isfinite(matrix).all())
                        self.assertTrue(((times >= start) & (times < start + 10)).all())
                print(f"RAW PASS {session} node={node}: packets={len(frame)}, payloads={frame.length.value_counts().to_dict()}", flush=True)

    def test_streamlit_controls_and_charts(self):
        app = AppTest.from_file(str(ROOT / "scripts" / "csi_viewer.py"), default_timeout=60)
        app.run()
        self.assertEqual(len(app.exception), 0, str(app.exception))
        self.assertEqual(len(app.error), 0, str(app.error))
        self.assertEqual(app.sidebar.selectbox[2].value, 384)
        for session in viewer.SESSIONS:
            for node in [1, 2]:
                app.sidebar.selectbox[0].select(session)
                app.sidebar.selectbox[1].select(node)
                app.run()
                self.assertEqual(len(app.exception), 0, str(app.exception))
                self.assertEqual(len(app.error), 0, str(app.error))
                self.assertEqual(len(app.metric), 4)
                self.assertGreaterEqual(len(app.dataframe), 1)
                print(f"UI PASS {session} node={node}", flush=True)
        for length in [128, 256, 384]:
            app.sidebar.selectbox[2].select(length).run()
            self.assertEqual(len(app.exception), 0, str(app.exception))
            self.assertEqual(len(app.error), 0, str(app.error))
        app.sidebar.checkbox[0].uncheck().run()
        self.assertEqual(len(app.exception), 0, str(app.exception))
        self.assertEqual(len(app.error), 0, str(app.error))
        # Submit a non-default bounded window through the actual UI form.
        next(x for x in app.number_input if x.label == "Bắt đầu (giây tương đối)").set_value(100.0)
        next(x for x in app.number_input if x.label == "Độ dài cửa sổ (s)").set_value(5.0)
        next(x for x in app.button if x.label == "Hiển thị cửa sổ").click().run()
        self.assertEqual(len(app.exception), 0, str(app.exception))
        self.assertEqual(len(app.error), 0, str(app.error))



class WindowFeatureTests(unittest.TestCase):
    def test_feature_formulas(self):
        matrix = np.tile([[0.0, 2.0], [2.0, 6.0]], (1, 96))
        f, pairs = viewer.window_features(matrix, np.array([0, 150_000_000]), np.array([-40., -44.]))
        expected = dict(packet_count=2, mean_rssi=-42., std_rssi=2., median_iat_ms=150.,
                        csi_mean_amplitude=2.5, csi_std_amplitude=np.sqrt(4.75),
                        temporal_motion_energy=3., temporal_rms_difference=np.sqrt(10.),
                        mean_temporal_std=1.5)
        for key, value in expected.items():
            self.assertAlmostEqual(f[key], value, msg=key)
        np.testing.assert_allclose(pairs, np.tile([1., 2.], 96))
        for n in [0, 1]:
            f, pairs = viewer.window_features(matrix[:n], np.array([0])[:n], np.array([-40.])[:n])
            self.assertEqual(f["packet_count"], n)
            self.assertTrue(np.isnan(f["temporal_motion_energy"]))
            self.assertTrue(np.isnan(f["median_iat_ms"]))
            self.assertTrue(np.isnan(pairs).all())

    def test_labeled_window_boundaries_and_payload_filter(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "node_01.jsonl"
            start = 10_000_000_000
            meta = {"runs": [{"receiver_run_id": "r"}],
                    "presence_pilot": {"interval": {"start_pi_ns": start, "end_pi_ns": start + 1800_000_000_000}}}
            meta_path = path.parent / "metadata.json"
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with path.open("w") as handle:
                for t, length in [(-1,384),(0,384),(1_000_000_000,384),(2_999_999_999,384),
                                  (3_000_000_000,384),(4_000_000_000,128),(4_000_000_001,256),
                                  (1799_999_999_999,384),(1800_000_000_000,384)]:
                    handle.write(json.dumps({"packet_type":"csi","receiver_run_id":"r",
                                             "host_rx_monotonic_ns":start+t,"datagram_b64":datagram(length)})+"\n")
            f,pairs,_ = viewer.analyze_windows(str(path),viewer.fingerprint(path),viewer.fingerprint(meta_path),3.0)
            self.assertEqual(len(f),600)
            self.assertEqual(f.packet_count.sum(),5)
            self.assertEqual(f.packet_count.iloc[0],3)
            self.assertEqual(f.packet_count.iloc[1],1)
            self.assertEqual(f.packet_count.iloc[-1],1)
            self.assertEqual(int((f.packet_count == 0).sum()),597)
            self.assertTrue(np.isnan(f.temporal_motion_energy.iloc[1]))
            np.testing.assert_allclose(pairs,0,atol=1e-12)
            for seconds in (0.0,7.0,61.0):
                with self.assertRaises(ValueError):
                    viewer.analyze_windows(str(path),viewer.fingerprint(path),viewer.fingerprint(meta_path),seconds)
            meta["runs"].append({"receiver_run_id":"another"})
            meta_path.write_text(json.dumps(meta), encoding="utf-8")
            with self.assertRaises(ValueError):
                viewer.analyze_windows(str(path),viewer.fingerprint(path),viewer.fingerprint(meta_path),3.0)

    def test_real_windows_and_summary(self):
        import pandas as pd
        frames=[]
        for node in (1,2):
            for label in viewer.SESSIONS:
                path=viewer.source_path(label,node)
                f,pairs,_=viewer.analyze_windows(str(path),viewer.fingerprint(path),
                                               viewer.fingerprint(path.parent/"metadata.json"),3.0)
                self.assertEqual(len(f),600)
                self.assertTrue((f.packet_count >= 2).all())
                self.assertTrue(np.isfinite(f[viewer.FEATURES]).all().all())
                self.assertEqual(pairs.shape,(192,))
                self.assertAlmostEqual(pairs.mean(),f.mean_temporal_std.mean(),places=10)
                index,_=viewer.read_index(str(path),viewer.fingerprint(path))
                selected,_=viewer.scoped(index,viewer.metadata(path),index.run.iloc[0],True)
                self.assertEqual(f.packet_count.sum(),int((selected.length==384).sum()))
                # First window independently decoded with the existing bounded reader.
                times,amp,total=viewer.window_amplitudes(path,selected,384,0.,3.,2000)
                self.assertEqual(total,len(amp))
                self.assertAlmostEqual(f.temporal_motion_energy.iloc[0],
                                       float(np.abs(np.diff(amp.astype(float),axis=0)).mean()),places=10)
                self.assertAlmostEqual(f.mean_temporal_std.iloc[0],
                                       float(amp.astype(float).std(axis=0).mean()),places=10)
                frames.append(f.assign(node=node,label=label))
                print(f"FEATURE PASS {label} node={node}: 600/600 valid windows; 384B packets={f.packet_count.sum()}",flush=True)
        data=pd.concat(frames,ignore_index=True)
        summary=viewer.feature_quantiles(data)
        self.assertEqual(len(summary),36)
        self.assertTrue((summary.valid_windows==600).all())
        separation=viewer.feature_separation(data)
        self.assertEqual(len(separation),18)
        print("FEATURE QUANTILES\n"+summary.to_string(index=False),flush=True)
        print("DESCRIPTIVE SEPARATION\n"+separation.to_string(index=False),flush=True)

    def test_feature_ui_both_nodes_and_independent_filters(self):
        app=AppTest.from_file(str(ROOT/"scripts"/"csi_viewer.py"),default_timeout=90).run()
        self.assertEqual(len(app.exception),0,str(app.exception))
        app.radio(key="feature_node_mode").set_value("Compare Node1 + Node2").run()
        self.assertEqual(len(app.exception),0,str(app.exception))
        self.assertEqual(len(app.error),0,str(app.error))
        def counts_table():
            return next(x.value for x in app.dataframe if "total_windows" in x.value.columns)
        self.assertEqual(len(counts_table()),4)
        self.assertTrue((counts_table().total_windows==600).all())
        app.sidebar.selectbox[2].select(128)
        app.sidebar.checkbox[0].uncheck()
        app.run()
        self.assertEqual(len(app.exception),0,str(app.exception))
        self.assertEqual(len(app.error),0,str(app.error))
        self.assertTrue((counts_table().total_windows==600).all())
        self.assertEqual(int(counts_table()["384B_packets"].sum()),68863)
        app.selectbox(key="feature_seconds").select(5.0).run()
        self.assertEqual(len(app.exception),0,str(app.exception))
        self.assertEqual(len(app.error),0,str(app.error))
        self.assertTrue((counts_table().total_windows==360).all())
        drift_table = next(x.value for x in app.dataframe if 'separation_to_drift_ratio' in x.value.columns)
        self.assertEqual(len(drift_table), 10)
        block_table = next(x.value for x in app.dataframe if 'block' in x.value.columns and 'valid_windows' in x.value.columns)
        self.assertEqual(len(block_table), 120)
        self.assertTrue((block_table.valid_windows == 100).all())
        app.radio(key="feature_node_mode").set_value("Node 2").run()
        self.assertEqual(len(app.exception),0,str(app.exception))
        self.assertEqual(len(counts_table()),2)
        self.assertTrue((counts_table().node==2).all())




class TemporalDriftTests(unittest.TestCase):
    def fixture(self, constant=False, same=False):
        import pandas as pd
        frames=[]
        for label in viewer.SESSIONS:
            t=np.arange(0,1800,3,dtype=float)
            values=np.zeros(600) if constant else t//300
            values=values+(0 if label=="EMPTY" or same else 10)
            f=pd.DataFrame({"node":1,"label":label,"start_s":t,"end_s":t+3})
            for feature in viewer.DRIFT_FEATURES:
                f[feature]=values
            frames.append(f)
        return pd.concat(frames,ignore_index=True)

    def test_block_boundaries_and_ratio(self):
        data,blocks,summary,comparisons=viewer.temporal_block_analysis(self.fixture())
        self.assertEqual(data.block.iloc[99],1)
        self.assertEqual(data.block.iloc[100],2)
        self.assertEqual(data.block.iloc[599],6)
        self.assertTrue((blocks.valid_windows==100).all())
        self.assertEqual(len(blocks),60)
        self.assertTrue((summary.class_gap==10).all())
        self.assertTrue((summary.within_empty_range==5).all())
        self.assertTrue((summary.within_occupied_range==5).all())
        self.assertTrue((summary.separation_to_drift_ratio==2).all())
        self.assertTrue(summary.stable_across_6_blocks.all())
        self.assertTrue((comparisons.occupied_minus_empty_median==10).all())
        bad=self.fixture()
        bad.loc[0,"end_s"]=5
        with self.assertRaises(ValueError):
            viewer.temporal_block_analysis(bad)

    def test_zero_drift_and_missing_block(self):
        _,_,s,_=viewer.temporal_block_analysis(self.fixture(constant=True))
        self.assertTrue(np.isinf(s.separation_to_drift_ratio).all())
        _,_,s,_=viewer.temporal_block_analysis(self.fixture(constant=True,same=True))
        self.assertTrue(s.separation_to_drift_ratio.isna().all())
        self.assertFalse(s.stable_across_6_blocks.any())
        data=self.fixture()
        data.loc[(data.label=="EMPTY") & (data.start_s<300),viewer.DRIFT_FEATURES]=np.nan
        _,b,s,_=viewer.temporal_block_analysis(data)
        self.assertEqual(int((b.valid_windows==0).sum()),5)
        self.assertTrue(s.separation_to_drift_ratio.isna().all())
        self.assertFalse(s.stable_across_6_blocks.any())

    def test_real_drift_and_report(self):
        import pandas as pd
        parts=[]
        for node in (1,2):
            for label in viewer.SESSIONS:
                path=viewer.source_path(label,node)
                f,_,_=viewer.analyze_windows(str(path),viewer.fingerprint(path),
                                           viewer.fingerprint(path.parent/"metadata.json"),3.)
                parts.append(f.assign(node=node,label=label))
        data,blocks,summary,comparisons=viewer.temporal_block_analysis(pd.concat(parts,ignore_index=True))
        self.assertEqual(len(data),2400)
        self.assertEqual(len(blocks),120)
        self.assertEqual(len(summary),10)
        self.assertEqual(len(comparisons),60)
        self.assertTrue((blocks.valid_windows==100).all())
        for row in summary.itertuples():
            part=data[data.node==row.node]
            em=part.loc[part.label=="EMPTY",row.feature].median()
            oc=part.loc[part.label=="OCCUPIED",row.feature].median()
            self.assertAlmostEqual(row.class_gap,abs(em-oc))
        print("TEMPORAL DRIFT SUMMARY\n"+summary.to_string(index=False),flush=True)
        print("BLOCK MEDIANS\n"+blocks.pivot(index=["node","label","feature"],columns="block",values="median").to_string(),flush=True)
        def table(df):
            lines=["| "+" | ".join(map(str,df.columns))+" |","| "+" | ".join(["---"]*len(df.columns))+" |"]
            for row in df.itertuples(index=False,name=None):
                lines.append("| "+" | ".join(f"{v:.6f}" if isinstance(v,float) else str(v) for v in row)+" |")
            return "\n".join(lines)
        report="""# Temporal block drift analysis

Only presence_empty_002 and presence_occupied_002, labeled 1800 s, CSI 384 bytes.
Node 1 and Node 2 separately. Fixed 3 s non-overlap windows, no shuffle.
Each node/label has 600 windows, 6 chronological blocks of 300 s, 100 valid windows per block.

class_gap = absolute difference of the two medians over all 600 windows.
Within-label range = max(block median) - min(block median).
Ratio = class_gap / max(within_empty_range, within_occupied_range).
Zero denominator: infinity for positive gap; 0/0 is NaN. Missing valid blocks: NaN.
Stable descriptive criterion: same direction in 6/6 blocks, disjoint IQR in 6/6 blocks, ratio > 1.
Drift flag: max within-label range >= class gap. These are descriptive rules, not statistical tests.

## Separation / drift

"""+table(summary)+"""

## Medians by node / label / block / feature

"""+table(blocks)+"""

## Signed between-label gaps in each block

"""+table(comparisons)+"""

## Interpretation limits

Label is completely confounded with session identity: one session per label. Consistent separation across blocks does not establish a causal label effect or remove session-specific offsets.
Relative-time overlays do not represent simultaneous measurements. Adjacent windows may be dependent.
Two nodes share collection sessions, so they are not independent session replications.
No classifier, random split, training, or raw-data writes.
"""
        (ROOT/"analysis"/"temporal_drift_report.md").write_text(report,encoding="utf-8")



if __name__ == "__main__":
    before = raw_hashes()
    print(f"Hashed {len(before)} raw files before tests.", flush=True)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__)))
    after = raw_hashes()
    unchanged = before == after
    print(f"RAW UNCHANGED: {unchanged} ({len(after)} files, SHA-256)", flush=True)
    if not result.wasSuccessful() or not unchanged:
        raise SystemExit(1)
    print("PASS: decoder, payload separation, bounded windows, all four sources, Streamlit UI, raw integrity.")




