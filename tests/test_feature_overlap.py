"""Tests for the judge-independent feature-overlap check. Run: pytest tests/test_feature_overlap.py -v"""
from scripts.feature_overlap import analyse, mentioned_features, normalise


def test_normalise_collapses_case_underscores_whitespace():
    assert normalise("Loan_Percent  INCOME") == "loan percent income"


def test_mentions_are_case_and_underscore_insensitive():
    cols = ["Contract", "loan_percent_income", "V14"]
    text = "CONTRACT is low and the loan percent income is 0.42; v14 is extreme"
    assert set(mentioned_features(text, cols)) == {
        "Contract",
        "loan_percent_income",
        "V14",
    }


def test_whole_words_only():
    # 'age' must not match inside 'average' or 'percentage'
    assert mentioned_features("The average percentage was high", ["age"]) == []
    assert mentioned_features("Customer age is 70", ["age"]) == ["age"]
    # V1 must not match V14
    assert mentioned_features("V14 is extreme", ["V1", "V14"]) == ["V14"]


def _case(cid, model, human):
    return {"case_id": cid, "model": model, "human_root_cause": human}


def _res(cid, ai, label):
    return {"case_id": cid, "ai_root_cause": ai, "match_label": label}


def test_analyse_overlap_unscorable_and_disagreements():
    cols = {"churn": ["Contract", "tenure"], "titanic": ["Sex", "Fare"]}
    dataset = [
        _case("churn_00", "churn", "Contract is month-to-month and tenure is short"),
        _case("churn_01", "churn", "Contract value is unusual"),
        _case("titanic_00", "titanic", "Sex is female but Fare is tiny"),
        _case("titanic_01", "titanic", "The passenger was unusual"),  # names no column
        _case("titanic_02", "titanic", "Fare is high"),  # errored (no result)
    ]
    results = {
        "detailed": [
            _res("churn_00", "tenure drives the failures", "NO_MATCH"),  # overlap yes, judge no
            _res("churn_01", "Fare is irrelevant; tenure matters", "MATCH"),  # overlap no, judge yes
            _res("titanic_00", "Sex dominates", "MATCH"),  # both yes
            _res("titanic_01", "Sex dominates", "NO_MATCH"),
        ]
    }
    a = analyse(results, dataset, cols)

    assert a["unscorable_cases"] == ["titanic_01"]
    assert a["overall"]["cases"] == 3 and a["overall"]["overlap"] == 2
    assert a["by_split"]["dev"]["cases"] == 2  # churn is a dev model
    assert a["by_split"]["heldout"]["cases"] == 1
    jv = a["judge_vs_overlap"]
    assert jv["judge_yes_overlap_yes"] == 1
    assert jv["judge_no_overlap_yes"] == 1
    assert jv["judge_yes_overlap_no"] == 1
    assert {r["case_id"] for r in a["disagreements"]} == {"churn_00", "churn_01"}
