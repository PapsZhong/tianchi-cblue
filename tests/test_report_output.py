from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from train_seq2seq_tasks import parse_report


def test_parse_generated_ascii_and_fullwidth_headers():
    raw = '主诉:发热现病史：两日辅助检查:既往史：不详诊断:待查建议：复查'
    assert parse_report(raw) == {
        '主诉':'发热','现病史':'两日','辅助检查':'','既往史':'不详','诊断':'待查','建议':'复查'
    }
