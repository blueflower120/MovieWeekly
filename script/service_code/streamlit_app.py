from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.db_code.feedback_repository import (
    list_user_rated_movies,
    list_user_saved_movies,
)
from script.db_code.movie_repository import get_movie_by_id
from script.db_code.new_release_repository import list_new_release_bucket
from script.db_code.user_repository import (
    authenticate_user,
    get_user_genre_preferences,
    register_user,
)
from script.service_code.feedback_service import submit_feedback
from script.service_code.recommend_service import (
    get_recommendations_for_user,
    onboard_user_and_get_recommendations,
)

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "sqlite" / "movieweekly.db"

GENRE_OPTIONS = [
    "Action",
    "Adventure",
    "Animation",
    "Children",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "IMAX",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


def main() -> None:
    st.set_page_config(
        page_title="MovieWeekly",
        page_icon="MW",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    initialize_session_state()
    st.title("MovieWeekly Recommendation System")

    if st.session_state["current_user"] is None:
        render_login_panel()
        return

    current_user = st.session_state["current_user"]
    st.sidebar.success(f"User: {current_user['username']}")
    if st.sidebar.button("Logout", use_container_width=True):
        reset_login_state()
        st.rerun()

    current_preferences = get_user_genre_preferences(
        user_id=int(current_user["user_id"]),
        db_path=DEFAULT_DB_PATH,
    )
    if current_user["status"] == "cold_start" and not current_preferences:
        render_onboarding_panel(current_user)
        return

    render_main_app(current_user)


def initialize_session_state() -> None:
    if "current_user" not in st.session_state:
        st.session_state["current_user"] = None
    if "latest_recommendation_payload" not in st.session_state:
        st.session_state["latest_recommendation_payload"] = None
    if "feedback_message" not in st.session_state:
        st.session_state["feedback_message"] = None


def reset_login_state() -> None:
    st.session_state["current_user"] = None
    st.session_state["latest_recommendation_payload"] = None
    st.session_state["feedback_message"] = None


def render_login_panel() -> None:
    st.subheader("Account")
    login_tab, register_tab = st.tabs(["Login", "Register"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            submitted = st.form_submit_button("Login")

        if submitted:
            try:
                user = authenticate_user(
                    username=username,
                    password=password,
                    db_path=DEFAULT_DB_PATH,
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state["current_user"] = user
                st.session_state["latest_recommendation_payload"] = None
                st.session_state["feedback_message"] = "Welcome back."
                st.rerun()

    with register_tab:
        st.caption("Registration requires an invite code.")
        with st.form("register_form"):
            username = st.text_input("Username", key="register_username")
            password = st.text_input("Password", type="password", key="register_password")
            invite_code = st.text_input("Invite Code", key="register_invite_code")
            submitted = st.form_submit_button("Register")

        if submitted:
            try:
                user = register_user(
                    username=username,
                    password=password,
                    invite_code=invite_code,
                    db_path=DEFAULT_DB_PATH,
                )
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.session_state["current_user"] = user
                st.session_state["latest_recommendation_payload"] = None
                st.session_state["feedback_message"] = (
                    "Registration successful. Let's start with your favorite genres."
                )
                st.rerun()


def render_onboarding_panel(current_user: dict[str, object]) -> None:
    st.subheader("Choose 3-5 Favorite Genres")
    if st.session_state["feedback_message"]:
        st.info(st.session_state["feedback_message"])
        st.session_state["feedback_message"] = None

    with st.form("onboarding_form"):
        selected_genres = st.multiselect(
            "Favorite Genres",
            options=GENRE_OPTIONS,
        )
        submitted = st.form_submit_button("Start Exploring")

    if not submitted:
        return

    if not 3 <= len(selected_genres) <= 5:
        st.error("Please choose between 3 and 5 genres.")
        return

    recommendation_payload = onboard_user_and_get_recommendations(
        user_id=int(current_user["user_id"]),
        selected_genres=selected_genres,
        db_path=DEFAULT_DB_PATH,
    )
    refreshed_user = dict(current_user)
    refreshed_user["status"] = recommendation_payload["pipeline_stage"]
    st.session_state["current_user"] = refreshed_user
    st.session_state["latest_recommendation_payload"] = recommendation_payload
    st.rerun()


def render_main_app(current_user: dict[str, object]) -> None:
    recommendation_payload = ensure_latest_recommendations(current_user)
    if st.session_state["feedback_message"]:
        st.success(st.session_state["feedback_message"])
        st.session_state["feedback_message"] = None

    tab_recommend, tab_new, tab_rated, tab_saved = st.tabs(
        ["Recommendation", "New", "Rated", "Saved"]
    )

    with tab_recommend:
        render_recommendation_tab(current_user, recommendation_payload)
    with tab_new:
        render_new_release_tab()
    with tab_rated:
        render_feedback_movie_tab(
            title="Rated Movies",
            feedback_rows=list_user_rated_movies(
                user_id=int(current_user["user_id"]),
                db_path=DEFAULT_DB_PATH,
            ),
            show_rating=True,
        )
    with tab_saved:
        render_feedback_movie_tab(
            title="Saved Movies",
            feedback_rows=list_user_saved_movies(
                user_id=int(current_user["user_id"]),
                db_path=DEFAULT_DB_PATH,
            ),
            show_rating=False,
        )


def ensure_latest_recommendations(current_user: dict[str, object]) -> dict[str, object]:
    latest_payload = st.session_state["latest_recommendation_payload"]
    if latest_payload is not None:
        return latest_payload

    recommendation_payload = get_recommendations_for_user(
        user_id=int(current_user["user_id"]),
        db_path=DEFAULT_DB_PATH,
    )
    st.session_state["latest_recommendation_payload"] = recommendation_payload
    return recommendation_payload


def render_recommendation_tab(
    current_user: dict[str, object],
    recommendation_payload: dict[str, object],
) -> None:
    st.subheader("Top 10 Recommendations")

    recommendation_rows = recommendation_payload.get("recommendations", [])
    if not recommendation_rows:
        st.warning("No recommendations available right now.")
        return

    for recommendation in recommendation_rows:
        render_movie_card(
            current_user=current_user,
            recommendation=recommendation,
            show_feedback_actions=True,
        )


def render_movie_card(
    current_user: dict[str, object],
    recommendation: dict[str, object],
    show_feedback_actions: bool = True,
    extra_text: str | None = None,
) -> None:
    with st.container(border=True):
        title = recommendation.get("title", "Unknown Title")
        year = recommendation.get("year")
        genres = parse_genres(recommendation.get("genres", "[]"))
        link = recommendation.get("link")

        st.markdown(f"### {title}")
        meta_text = f"Year: {year if year is not None else 'Unknown'}"
        if genres:
            meta_text += f" | Genre: {', '.join(genres)}"
        st.write(meta_text)
        if extra_text:
            st.caption(extra_text)

        if not show_feedback_actions:
            if link:
                st.link_button("Open Link", link, use_container_width=True)
            return

        movie_id = int(recommendation["movie_id"])
        interaction_cols = st.columns([1.0, 1.4, 1.0, 1.2])
        with interaction_cols[0]:
            if link:
                st.link_button("Open Link", link, use_container_width=True)
            else:
                st.button("No Link", key=f"nolink_{movie_id}", disabled=True, use_container_width=True)
        with interaction_cols[1]:
            rating_value = st.selectbox(
                "Rate",
                options=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
                index=7,
                key=f"rating_select_{movie_id}",
                label_visibility="collapsed",
            )
            if st.button("Rate", key=f"rate_{movie_id}", use_container_width=True):
                handle_feedback_action(
                    current_user=current_user,
                    movie_id=movie_id,
                    feedback_type="rate",
                    rating=rating_value,
                )
        with interaction_cols[2]:
            if st.button("Save", key=f"save_{movie_id}", use_container_width=True):
                handle_feedback_action(
                    current_user=current_user,
                    movie_id=movie_id,
                    feedback_type="save",
                )
        with interaction_cols[3]:
            if st.button(
                "Not Interested",
                key=f"not_{movie_id}",
                use_container_width=True,
            ):
                handle_feedback_action(
                    current_user=current_user,
                    movie_id=movie_id,
                    feedback_type="not_interested",
                )


def handle_feedback_action(
    current_user: dict[str, object],
    movie_id: int,
    feedback_type: str,
    rating: float | None = None,
) -> None:
    payload = submit_feedback(
        user_id=int(current_user["user_id"]),
        movie_id=int(movie_id),
        feedback_type=feedback_type,
        rating=rating,
        db_path=DEFAULT_DB_PATH,
        refresh_recommendation=False,
    )
    current_user["status"] = payload["current_status"]
    st.session_state["current_user"] = current_user
    if payload["current_status"] == "normal":
        st.session_state["feedback_message"] = (
            "Feedback saved. Your personalized recommendations will be refreshed in the next update."
        )
    else:
        st.session_state["feedback_message"] = "Feedback saved."
    st.rerun()


def render_new_release_tab() -> None:
    st.subheader("New Releases")
    week_1_rows = sample_bucket_movies(bucket_week=1, sample_size=5, exclude_movie_ids=set())
    selected_movie_ids = {int(row["movie_id"]) for row in week_1_rows}
    week_2_rows = sample_bucket_movies(bucket_week=2, sample_size=3, exclude_movie_ids=selected_movie_ids)
    selected_movie_ids.update(int(row["movie_id"]) for row in week_2_rows)
    week_3_rows = sample_bucket_movies(bucket_week=3, sample_size=2, exclude_movie_ids=selected_movie_ids)
    new_release_rows = week_1_rows + week_2_rows + week_3_rows

    if not new_release_rows:
        st.info("No new releases available right now.")
        return

    current_user = st.session_state["current_user"]
    bucket_labels = {
        1: "This Week's New Movie",
        2: "Last Week's New Movie",
        3: "Two Weeks Ago",
    }
    for row in new_release_rows:
        render_movie_card(
            current_user=current_user,
            recommendation={
                "movie_id": int(row["movie_id"]),
                "title": row.get("title"),
                "year": row.get("year"),
                "genres": row.get("genres"),
                "link": row.get("link"),
            },
            show_feedback_actions=True,
            extra_text=bucket_labels.get(int(row["bucket_week"]), "New Release"),
        )


def sample_bucket_movies(
    bucket_week: int,
    sample_size: int,
    exclude_movie_ids: set[int],
) -> list[dict[str, object]]:
    bucket_rows = list_new_release_bucket(bucket_week=bucket_week, db_path=DEFAULT_DB_PATH)
    filtered_rows = [
        row for row in bucket_rows if int(row["movie_id"]) not in exclude_movie_ids
    ]
    return filtered_rows[:sample_size]


def render_feedback_movie_tab(
    title: str,
    feedback_rows: list[dict[str, object]],
    show_rating: bool,
) -> None:
    st.subheader(title)
    if not feedback_rows:
        st.info("No records yet.")
        return

    current_user = st.session_state["current_user"]
    for row in feedback_rows:
        movie = get_movie_by_id(int(row["movie_id"]), db_path=DEFAULT_DB_PATH)
        if movie is None:
            continue
        extra_text = f"Added at: {row.get('created_at', 'Unknown')}"
        if show_rating:
            extra_text += f" | Your Rating: {row.get('inferred_rating', 'Unknown')}"
        render_movie_card(
            current_user=current_user,
            recommendation=movie,
            show_feedback_actions=False,
            extra_text=extra_text,
        )


def parse_genres(raw_value: object) -> list[str]:
    if raw_value is None:
        return []
    if isinstance(raw_value, list):
        return [str(item).strip() for item in raw_value if str(item).strip()]

    raw_text = str(raw_value).strip()
    if not raw_text:
        return []
    if raw_text.startswith("[") and raw_text.endswith("]"):
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
    if "|" in raw_text:
        return [part.strip() for part in raw_text.split("|") if part.strip()]
    return [raw_text]


if __name__ == "__main__":
    main()
