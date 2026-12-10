"""The model artifact: explicit parameters that reproduce the fitted scikit-learn B0 pair, a tamper-evident id, and training-window guards."""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from nflpred.data.asof import LeakageError
from nflpred.models import game_model as G
from nflpred.models.live_b0 import fit_b0_artifact
from nflpred.predictions.artifact import ArtifactError, ModelArtifact, assert_training_rows

FEATS = list(G.B0_FEATURES)
T0 = pd.Timestamp("2026-12-09T18:45:42Z")
CREATED = pd.Timestamp("2026-12-10T10:00:00Z")


def synth(n_per=60, first=1999, last=2012, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(first, last + 1):
        for k in range(n_per):
            elo = rng.normal(0, 90)
            margin = int(round(0.035 * elo + 2.0 + rng.normal(0, 13)))
            rows.append({"game_id": f"{s}_{k}", "season": s, "week": 1 + k % 18, "elo_diff": elo, "rest_diff": float(rng.integers(-3, 4)),
                         "neutral_site": float(rng.random() < 0.04), "is_playoff": float(rng.random() < 0.03), "div_game": float(rng.random() < 0.33),
                         "indoor_prior": np.nan if rng.random() < 0.08 else float(rng.choice([0.0, 1.0, 0.5])),
                         "margin": float(margin), "home_win": float(margin > 0), "tie": float(margin == 0)})
    return pd.DataFrame(rows)


def known_at(df, lag_days=2):
    # each season's results known 2 days after a nominal date in that season: always long before T0
    return pd.Series([pd.Timestamp(f"{s}-12-31", tz="UTC") + pd.Timedelta(days=lag_days) for s in df["season"]], index=df["game_id"].to_numpy())


def fit(df, target=2013, **kw):
    args = dict(target_season=target, as_of_fit=T0, data_snapshot_id="snap-test", frame_hash="h", code_commit="c" * 40, config_hash="cfg",
                created_at=CREATED, first_season=1999)
    args.update(kw)
    return fit_b0_artifact(df, known_at(df), **args)


@pytest.fixture(scope="module")
def df():
    return synth()


@pytest.fixture(scope="module")
def art(df):
    return fit(df)


def sk_models(df, target=2013):
    d = df[(df["season"] < target) & df["margin"].notna()]
    spec = G.b0()
    c = d[d["tie"] == 0]
    return spec.classifier().build().fit(c[FEATS], c["home_win"]), spec.regression().factory().fit(d[FEATS], d["margin"])


def test_training_metadata_names_the_window(art, df):
    assert art.train_seasons == tuple(range(1999, 2013)) and art.train["last_season"] == 2012 and art.train["target_season"] == 2013
    assert art.train["n_classifier"] == int((df["tie"] == 0).sum()) and art.train["n_margin"] == len(df)
    assert art.max_train_known_at < T0 and art.modelled_missing == ("indoor_prior",)


def test_artifact_reproduces_the_scikit_learn_models_to_1e_12(art, df):
    clf, reg = sk_models(df)
    test = synth(30, 2013, 2013, seed=5)
    X = test[FEATS].to_numpy(dtype=float)
    p, mu, sd = art.predict_matrix(X)
    assert np.abs(p - clf.predict_proba(test[FEATS])[:, 1]).max() < 1e-12
    assert np.abs(mu - reg.predict(test[FEATS])).max() < 1e-12
    assert sd == pytest.approx(reg.predict_sigma(test[FEATS])[0], abs=1e-12)
    # row-wise API agrees with the batch
    one = art.predict({f: (None if np.isnan(X[3, i]) else float(X[3, i])) for i, f in enumerate(FEATS)})
    assert one.p_home_win == pytest.approx(p[3], abs=1e-15) and one.margin_mean == pytest.approx(mu[3], abs=1e-12)


def test_a_missing_value_follows_the_models_indicator_path(art, df):
    clf, _ = sk_models(df)
    row = synth(1, 2013, 2013, seed=7).iloc[0].copy()
    row["indoor_prior"] = np.nan
    X = pd.DataFrame([row[FEATS]], dtype=float)
    assert art.predict_matrix(X.to_numpy())[0][0] == pytest.approx(clf.predict_proba(X)[0, 1], abs=1e-12)
    out = art.predict({f: (None if np.isnan(row[f]) else float(row[f])) for f in FEATS})
    assert any("indoor_prior" in d for d in out.degraded) and any(f.name == "missing:indoor_prior" for f in out.factors)


def test_factors_sum_exactly_to_the_logit(art):
    rng = np.random.default_rng(1)
    for _ in range(20):
        vals = {"elo_diff": float(rng.normal(0, 80)), "rest_diff": float(rng.integers(-3, 4)), "neutral_site": 0.0, "is_playoff": 0.0,
                "div_game": float(rng.integers(0, 2)), "indoor_prior": None if rng.random() < 0.3 else 0.5}
        r = art.predict(vals)
        assert sum(f.value for f in r.factors) + art.classifier["intercept"] == pytest.approx(r.logit, abs=1e-12)
        assert 0.0 < r.p_home_win < 1.0 and r.margin_sd == art.margin["sigma"]


def test_json_round_trip_is_bit_identical(art, df):
    text = art.to_json()
    back = ModelArtifact.from_json(text)
    assert back == art and back.to_json() == text and back.verify()
    X = synth(40, 2013, 2013, seed=9)[FEATS].to_numpy(dtype=float)
    for a, b in zip(art.predict_matrix(X), back.predict_matrix(X)):
        assert np.array_equal(np.asarray(a), np.asarray(b))           # exact, not approximately equal


def test_a_changed_byte_is_detected(art):
    d = json.loads(art.to_json())
    d["classifier"]["coef"][0] += 1e-9
    with pytest.raises(ArtifactError, match="altered"):
        ModelArtifact.from_json(json.dumps(d))
    d = json.loads(art.to_json())
    d["created_at"] = "2020-01-01T00:00:00.000000Z"                   # even the creation time is covered by the id
    with pytest.raises(ArtifactError, match="altered"):
        ModelArtifact.from_json(json.dumps(d))
    d = json.loads(art.to_json())
    del d["margin"]
    with pytest.raises(ArtifactError, match="missing"):
        ModelArtifact.from_json(json.dumps(d))


def test_shape_inconsistency_is_refused(art):
    bad = dataclasses.replace(art, classifier={**art.classifier, "coef": art.classifier["coef"][:-1]})
    bad = dataclasses.replace(bad, model_id=bad.expected_id())
    with pytest.raises(ArtifactError, match="shapes"):
        ModelArtifact.from_json(bad.to_json())


def test_identity_covers_everything_but_params_hash_only_the_fit(art, df):
    later = fit(df, created_at=CREATED + pd.Timedelta(hours=1))
    assert later.params_hash() == art.params_hash() and later.model_id != art.model_id
    other = fit(df, target=2012)                                       # a different training window is a different fit
    assert other.params_hash() != art.params_hash()
    assert fit(df).model_id == art.model_id                            # deterministic: same data, same time, same id


def test_an_artifact_cannot_be_scored_on_a_season_it_trained_on(art):
    art.assert_scorable([2013, 2014])
    with pytest.raises(LeakageError, match="in-sample"):
        art.assert_scorable([2012, 2013])
    with pytest.raises(LeakageError):
        art.assert_scorable([1999])


def test_training_rows_must_precede_the_target_season(df):
    ok = df[df["season"] < 2013]
    assert_training_rows(ok["season"], [T0 - pd.Timedelta(days=400)] * len(ok), target_season=2013, as_of=T0)
    mixed = pd.concat([df, synth(5, 2013, 2013, seed=3)], ignore_index=True)
    with pytest.raises(LeakageError, match="not before the target season"):
        assert_training_rows(mixed["season"], [T0 - pd.Timedelta(days=400)] * len(mixed), target_season=2013, as_of=T0)


def test_fit_never_trains_on_the_target_season_or_later(df):
    mixed = pd.concat([df, synth(40, 2013, 2014, seed=3)], ignore_index=True)
    a = fit(mixed, target=2013)
    assert a.train_seasons == tuple(range(1999, 2013)) and a.train["n_margin"] == len(df)
    assert a.params_hash() == fit(df, target=2013).params_hash()         # the extra later rows changed nothing
    b = fit(mixed, target=2012)
    assert b.train_seasons == tuple(range(1999, 2012)) and b.params_hash() != a.params_hash()


def test_training_rows_must_be_known_strictly_before_as_of(df):
    ok = df[df["season"] < 2013]
    ks = [T0 - pd.Timedelta(days=1)] * len(ok)
    assert_training_rows(ok["season"], ks, target_season=2013, as_of=T0)
    ks[5] = T0                                                          # one result known exactly at as_of: not strictly before
    with pytest.raises(LeakageError, match="strictly before as_of"):
        assert_training_rows(ok["season"], ks, target_season=2013, as_of=T0)
    ks[5] = T0 + pd.Timedelta(days=30)
    with pytest.raises(LeakageError):
        assert_training_rows(ok["season"], ks, target_season=2013, as_of=T0)


def test_fit_refuses_a_training_game_with_no_availability_time(df):
    ka = known_at(df)
    ka.iloc[10] = pd.NaT
    with pytest.raises(ValueError, match="result_available_at"):
        fit_b0_artifact(df, ka, target_season=2013, as_of_fit=T0, data_snapshot_id="s", frame_hash="h", code_commit="c", config_hash="x", created_at=CREATED)


def test_ties_are_excluded_from_the_classifier_only(df):
    d = df.copy()
    d.loc[d.index[:7], ["margin", "home_win", "tie"]] = [0.0, 0.0, 1.0]
    a = fit(d)
    assert a.train["n_classifier"] == int((d["tie"] == 0).sum()) and a.train["n_margin"] == len(d)
