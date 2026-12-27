"""Cấu hình pytest: thêm app/ vào sys.path và cô lập mọi file dữ liệu ghi ra (tham số, kho học, KB)."""

import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.join(ROOT, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


CO_KHO_BAI = os.path.exists(os.path.join(APP_DIR, "seed", "external", "corpus.json"))
CAN_KHO_BAI = ("test_external_corpus.py", "test_chon_chu_de.py", "test_network_growth_behaviours",
               "test_emergent_chambers_and_polarisation")


def pytest_collection_modifyitems(items):
    """Bỏ qua các test cần kho bài ngoài khi bản mã nguồn không kèm app/seed/external/corpus.json."""
    if CO_KHO_BAI:
        return
    for item in items:
        if any(ten in item.nodeid for ten in CAN_KHO_BAI):
            item.add_marker(pytest.mark.skip(reason="cần app/seed/external/corpus.json"))


@pytest.fixture(autouse=True)
def _isolated_params(tmp_path, monkeypatch):
    from core import echo_params
    monkeypatch.setattr(echo_params, "PARAMS_PATH", str(tmp_path / "echo_params.json"))
    yield


@pytest.fixture
def doc01_df():
    return pd.read_csv(os.path.join(FIXTURES, "doc01_example.csv"), dtype={"event_id": str, "source": str, "target": str})


DOC01_PARTITION = {"a1": 0, "a2": 0, "a3": 0, "a4": 0, "a5": 0, "x": 1, "c1": 2, "c2": 2, "c3": 3, "c4": 3}


def doc01_params(**kw):
    from core.echo_params import get_params
    return get_params({"dung_phan_vi": False, "k_dat": 3, "so_chi_so_toi_thieu": 3, **kw})


def run_user_echo(df, partition, params, classification):
    """df → (df_annot, g, user_df đã có nhãn, classification sau C6)."""
    from core import echo_detector as ed
    from core import graph_builder as gb
    from core import topic_profile as tp
    from core import user_echo as ue
    df_annot, _ = tp.annotate_basic(df)
    g = gb.build_directed_graph(df_annot)
    udf = ue.compute_user_indicators(df_annot, g, partition, params)
    udf, _ = ue.apply_thresholds(udf, params)
    cls = ed.apply_user_condition(classification, udf, params)
    udf = ue.assign_labels(udf, g, partition, cls, params)
    return df_annot, g, udf, cls
