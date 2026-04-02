import pandas as pd

ratting_positive = 5.0


def main() -> None:
    ratings = pd.read_csv("../../data/raw/ratings.csv").sort_values(["userId", "timestamp", "movieId"])
    positive = ratings[ratings["rating"] == ratting_positive].copy()

    positive["positive_order"] = positive.groupby("userId").cumcount()
    positive["positive_count"] = positive.groupby("userId")["movieId"].transform("size")

    eval_positive = positive[positive["positive_count"] >= 3].copy()
    valid = eval_positive[
        eval_positive["positive_order"] == eval_positive["positive_count"] - 2
    ].copy()
    test = eval_positive[
        eval_positive["positive_order"] == eval_positive["positive_count"] - 1
    ].copy()

    valid = valid.rename(
        columns={
            "movieId": "valid_movieId",
            "rating": "valid_rating",
            "timestamp": "valid_timestamp",
        }
    )[["userId", "valid_movieId", "valid_rating", "valid_timestamp"]]

    test = test.rename(
        columns={
            "movieId": "test_movieId",
            "rating": "test_rating",
            "timestamp": "test_timestamp",
        }
    )[["userId", "test_movieId", "test_rating", "test_timestamp"]]

    user_marks = valid.merge(test, on="userId", how="inner")

    train = ratings.merge(user_marks[["userId", "valid_timestamp"]], on="userId", how="inner")
    train = train[train["timestamp"] < train["valid_timestamp"]].copy()
    train = train.drop(columns=["valid_timestamp"])

    test_history = ratings.merge(
        user_marks[["userId", "test_timestamp"]], on="userId", how="inner"
    )
    test_history = test_history[test_history["timestamp"] < test_history["test_timestamp"]].copy()
    test_history = test_history.drop(columns=["test_timestamp"])

    train_movie_ids = set(train["movieId"].unique())
    user_marks = user_marks[
        user_marks["valid_movieId"].isin(train_movie_ids)
        & user_marks["test_movieId"].isin(train_movie_ids)
    ].copy()

    kept_users = set(user_marks["userId"].unique())
    train = train[train["userId"].isin(kept_users)].copy()
    test_history = test_history[test_history["userId"].isin(kept_users)].copy()

    valid_output = user_marks[
        ["userId", "valid_movieId", "valid_rating", "valid_timestamp"]
    ].rename(
        columns={
            "valid_movieId": "movieId",
            "valid_rating": "rating",
            "valid_timestamp": "timestamp",
        }
    )
    test_output = user_marks[
        ["userId", "test_movieId", "test_rating", "test_timestamp"]
    ].rename(
        columns={
            "test_movieId": "movieId",
            "test_rating": "rating",
            "test_timestamp": "timestamp",
        }
    )

    train = train.sort_values(["userId", "timestamp", "movieId"])
    valid_output = valid_output.sort_values(["userId"])
    test_output = test_output.sort_values(["userId"])
    test_history = test_history.sort_values(["userId", "timestamp", "movieId"])

    train.to_csv("../../data/processed/dataset/train.csv", index=False)
    valid_output.to_csv("../../data/processed/dataset/valid.csv", index=False)
    test_output.to_csv( "../../data/processed/dataset/test.csv", index=False)
    test_history.to_csv("../../data/processed/dataset/test_history.csv", index=False)

    print(f"train: {len(train)} rows")
    print(f"valid: {len(valid_output)} rows")
    print(f"test: {len(test_output)} rows")
    print(f"test_history: {len(test_history)} rows")


if __name__ == "__main__":
    main()
