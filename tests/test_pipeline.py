"""Guards against the leaks that inflated the first published scores."""
import numpy as np
import pandas as pd
import pytest

from src.features import build_feature_matrix
from src.model import make_student_splits

M, P = 'AAA', '2013J'


@pytest.fixture
def raw(tmp_path):
    def info(sid, result):
        return dict(code_module=M, code_presentation=P, id_student=sid, gender='F', region='Wales',
                    highest_education='HE Qualification', imd_band='10-20', age_band='0-35',
                    num_of_prev_attempts=0, studied_credits=60, disability='N', final_result=result)

    def reg(sid, left):
        return dict(code_module=M, code_presentation=P, id_student=sid,
                    date_registration=-30, date_unregistration=left)

    def click(sid, day, n):
        return dict(code_module=M, code_presentation=P, id_student=sid, id_site=1, date=day, sum_click=n)

    # 1 stays, 2 left on the cutoff day, 3 leaves the day after, 4 was active only before the start
    frames = {
        'studentInfo': [info(1, 'Pass'), info(2, 'Withdrawn'), info(3, 'Withdrawn'), info(4, 'Fail')],
        'studentRegistration': [reg(1, None), reg(2, 42), reg(3, 43), reg(4, None)],
        'studentVle': [click(1, 10, 5), click(1, 43, 999), click(2, 5, 3), click(3, 40, 7), click(4, -5, 8)],
        'assessments': [dict(code_module=M, code_presentation=P, id_assessment=i, assessment_type='TMA',
                             date=d, weight=10) for i, d in [(1, 19), (2, 60)]],
        'studentAssessment': [dict(id_assessment=1, id_student=1, date_submitted=18, is_banked=0, score=70),
                              dict(id_assessment=2, id_student=1, date_submitted=59, is_banked=0, score=10)],
    }
    for name, rows in frames.items():
        pd.DataFrame(rows).to_csv(tmp_path / f'{name}.csv', index=False)
    return tmp_path


def test_cohort_and_cutoff(raw):
    X, y = build_feature_matrix(raw, save_dir=raw / 'out')
    X = X.reset_index().set_index('id_student')
    assert list(X.index) == [1, 3, 4]              # already-withdrawn student 2 is gone
    assert y.tolist() == [0, 1, 0]
    assert X.loc[1, 'total_clicks_w6'] == 5        # day-43 clicks ignored
    assert X.loc[1, 'submission_count_w6'] == 1    # day-59 submission ignored
    assert X.loc[4, 'pre_course_clicks'] == 8
    assert X.loc[4, 'days_since_last_vle'] == 42


def test_no_label_derived_or_protected_features(raw):
    X, _ = build_feature_matrix(raw, save_dir=raw / 'out')
    banned = ('financial', 'credit_load', 'overload', 'gender', 'disability', 'imd', 'age_band', 'region')
    assert not [c for c in X.columns if c.startswith(banned)]


def test_split_keeps_students_apart_and_ignores_cohort_filter():
    ids = np.arange(200)
    X = pd.DataFrame({'code_module': M, 'code_presentation': P,
                      'id_student': np.repeat(ids, 2), 'f': np.repeat(ids, 2)})
    y = pd.Series(np.tile([0, 1], 200))
    train, val, test, *_ = make_student_splits(X, y, ids)
    parts = [set(s['f']) for s in (train, val, test)]
    assert sum(map(len, parts)) == 200 and not (parts[0] & parts[1] | parts[0] & parts[2] | parts[1] & parts[2])
    keep = X['id_student'] % 3 > 0
    smaller_test = make_student_splits(X[keep], y[keep], ids)[2]
    assert set(smaller_test['f']) == {i for i in parts[2] if i % 3 > 0}
