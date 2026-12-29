from pricing.database import HistoryStore


def test_history_survives_reopen_and_can_be_deleted(tmp_path, recommender, good_inputs):
    path = tmp_path / "history.db"
    number = HistoryStore(path).save(good_inputs, recommender.recommend(good_inputs))
    reopened = HistoryStore(path)                      # same as restarting the app
    history = reopened.all()
    assert history.recommendation_id.tolist() == [number]
    assert history.weekend.iloc[0] == 9
    assert reopened.delete(number) and reopened.all().empty


def test_text_is_stored_as_data_not_sql(tmp_path, recommender, good_inputs):
    store = HistoryStore(tmp_path / "history.db")
    result = recommender.recommend(good_inputs)
    store.save({**good_inputs, "category": "x'); DROP TABLE recommendations;--"}, result)
    assert len(store.all()) == 1
    assert store.clear() == 1
