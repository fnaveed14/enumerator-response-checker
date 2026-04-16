import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO

st.set_page_config(page_title="Enumerator Response Pattern Checker", layout="wide")

# =========================================================
# PAGE HEADER
# =========================================================
st.title("Enumerator Response Pattern Checker")
st.caption(
    "Upload a survey dataset to identify repeated response patterns by enumerator "
    "for single-choice and multiple-choice questions."
)

st.markdown("""
This tool helps identify whether an enumerator may be repeating the same response patterns too often.

### What it checks
- **Single-choice questions**: whether one answer is repeated too frequently by an enumerator
- **Multiple-choice questions**: whether the same combination of selected options is repeated too frequently
- **Multiple-choice options**: whether an enumerator repeatedly selects the same option across many interviews

### Important note
A **flag does not automatically mean data fabrication**. It only highlights patterns that may need closer review.
""")

# =========================================================
# CONFIG
# =========================================================
DEFAULT_POSSIBLE_ENUMERATOR_NAMES = [
    "Enumerator Name", "enumerator_name", "Enumerator", "enumerator",
    "enum_name", "Interviewer", "interviewer", "interviewer_name",
    "_submitted_by", "submitted_by"
]

DEFAULT_POSSIBLE_DATE_NAMES = [
    "Date of the interview", "date of the interview", "Interview Date",
    "interview_date", "date", "Date", "submission_date", "_submission_time"
]

DEFAULT_POSSIBLE_PROVINCE_NAMES = [
    "Province Name", "province_name", "Province", "province"
]

DEFAULT_POSSIBLE_DISTRICT_NAMES = [
    "District Name", "district_name", "District", "district"
]

COMMON_META_HINTS = [
    "start", "end", "today", "audit", "audit_url", "date", "time",
    "_id", "_uuid", "_submission_time", "_validation_status",
    "_notes", "_status", "_submitted_by", "__version__", "_tags",
    "meta/rootuuid", "_index", "instanceid", "deviceid", "simserial",
    "subscriberid", "phonenumber", "username", "case_id", "record",
    "location_filter", "url", "duration"
]

# =========================================================
# HELPERS
# =========================================================
@st.cache_data
def read_file_cached(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    from io import BytesIO
    bio = BytesIO(file_bytes)
    name = file_name.lower()

    if name.endswith(".csv"):
        try:
            return pd.read_csv(bio)
        except Exception:
            bio.seek(0)
            return pd.read_csv(bio, encoding="latin1")
    elif name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(bio)
    else:
        raise ValueError("Unsupported file type. Please upload CSV or Excel.")


def clean_text_series(series):
    s = series.copy().astype("object")
    s = s.replace(
        {
            "": np.nan,
            " ": np.nan,
            "nan": np.nan,
            "NaN": np.nan,
            "None": np.nan,
            "none": np.nan,
            "NULL": np.nan,
            "null": np.nan,
        }
    ).infer_objects(copy=False)
    return s


def safe_numeric(series):
    return pd.to_numeric(series, errors="coerce")


def is_binary_column(series):
    vals = safe_numeric(series).dropna().unique().tolist()
    vals = set(vals)
    return len(vals) > 0 and vals.issubset({0, 1})


def guess_column(columns, candidates):
    lower_map = {str(c).lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def to_datetime_series(series):
    dt = pd.to_datetime(series, errors="coerce", dayfirst=True)
    if dt.notna().mean() < 0.5:
        dt = pd.to_datetime(series, errors="coerce", dayfirst=False)
    return dt


@st.cache_data
def detect_multiselect_groups_cached(df):
    raw_groups = {}

    for col in df.columns:
        col_str = str(col)
        if "/" in col_str:
            base, option = col_str.split("/", 1)
            base = base.strip()
            raw_groups.setdefault(base, []).append(col)

    groups = {}
    base_text_columns = set()
    multi_option_cols = set()

    for base, cols in raw_groups.items():
        binary_cols = [c for c in cols if is_binary_column(df[c])]
        if len(binary_cols) >= 2:
            groups[base] = sorted(binary_cols)
            multi_option_cols.update(binary_cols)
            if base in df.columns:
                base_text_columns.add(base)

    return groups, list(multi_option_cols), list(base_text_columns)


@st.cache_data
def detect_metadata_columns_cached(df, enumerator_col, excluded_cols_tuple):
    excluded_cols = set(excluded_cols_tuple)
    meta_cols = []

    for col in df.columns:
        c = str(col).strip()
        c_lower = c.lower()

        if col == enumerator_col:
            meta_cols.append(col)
            continue

        if col in excluded_cols:
            continue

        if any(hint in c_lower for hint in COMMON_META_HINTS):
            meta_cols.append(col)
            continue

        num = safe_numeric(df[col])
        numeric_ratio = num.notna().mean()
        nunique = df[col].nunique(dropna=True)

        if numeric_ratio > 0.95 and nunique > min(20, len(df)):
            meta_cols.append(col)
            continue

    return sorted(list(set(meta_cols)))


@st.cache_data
def detect_single_choice_candidates_cached(df, enumerator_col, excluded_cols_tuple, metadata_cols_tuple):
    excluded_cols = set(excluded_cols_tuple)
    metadata_cols = set(metadata_cols_tuple)
    candidates = []

    for col in df.columns:
        if col == enumerator_col:
            continue
        if col in excluded_cols:
            continue
        if col in metadata_cols:
            continue

        series = clean_text_series(df[col])
        non_null = series.dropna()

        if len(non_null) == 0:
            continue

        num = safe_numeric(series)
        numeric_ratio = num.notna().mean()

        if numeric_ratio > 0.95:
            nunique = non_null.nunique()
            if nunique > min(15, len(non_null)):
                continue

        candidates.append(col)

    return candidates


def multi_groups_to_df(groups, base_text_columns):
    rows = []
    for base, cols in groups.items():
        for c in cols:
            rows.append({
                "Question group": base,
                "Base text column exists": "Yes" if base in base_text_columns else "No",
                "Option column": c,
                "Option label": str(c).split("/", 1)[1].strip() if "/" in str(c) else c
            })

    if rows:
        return pd.DataFrame(rows)

    return pd.DataFrame(columns=["Question group", "Base text column exists", "Option column", "Option label"])


def summarize_column(series):
    s = clean_text_series(series)
    non_null = s.dropna()
    return {
        "non_null": int(non_null.shape[0]),
        "unique_values": int(non_null.nunique()),
        "sample_values": ", ".join(map(str, non_null.astype(str).unique()[:5]))
    }


def build_multiselect_combo(df, option_cols):
    temp = df[option_cols].copy()
    for c in option_cols:
        temp[c] = safe_numeric(temp[c]).fillna(0)

    def row_to_combo(row):
        selected = []
        for c in option_cols:
            if row[c] == 1:
                selected.append(str(c).split("/", 1)[1].strip())
        if not selected:
            return "None selected"
        return " | ".join(selected)

    return temp.apply(row_to_combo, axis=1)


def apply_filters(
    df,
    enumerator_col,
    selected_enumerators=None,
    province_col=None,
    selected_provinces=None,
    district_col=None,
    selected_districts=None,
    date_col=None,
    from_date=None,
    to_date=None,
    selected_filter_cols=None,
    filter_values_dict=None
):
    filtered = df.copy()

    if selected_enumerators:
        filtered = filtered[filtered[enumerator_col].astype(str).isin(selected_enumerators)]

    if province_col and selected_provinces:
        filtered = filtered[filtered[province_col].astype(str).isin(selected_provinces)]

    if district_col and selected_districts:
        filtered = filtered[filtered[district_col].astype(str).isin(selected_districts)]

    if date_col and date_col in filtered.columns:
        dt = to_datetime_series(filtered[date_col])
        filtered = filtered.assign(__parsed_interview_date=dt)

        if from_date is not None:
            filtered = filtered[filtered["__parsed_interview_date"].dt.date >= from_date]

        if to_date is not None:
            filtered = filtered[filtered["__parsed_interview_date"].dt.date <= to_date]

    if selected_filter_cols and filter_values_dict:
        for col in selected_filter_cols:
            vals = filter_values_dict.get(col, [])
            if vals:
                filtered = filtered[filtered[col].astype(str).isin(vals)]

    if "__parsed_interview_date" in filtered.columns:
        filtered = filtered.drop(columns="__parsed_interview_date")

    return filtered


def analyze_single_select(df, enumerator_col, question_cols, min_n=10, flag_threshold=0.80):
    results = []

    for q in question_cols:
        if q not in df.columns:
            continue

        temp = df[[enumerator_col, q]].copy()
        temp[q] = clean_text_series(temp[q]).astype(str).str.strip()
        temp.loc[temp[q].isin(["nan", "None", "none", ""]), q] = np.nan
        temp = temp.dropna(subset=[enumerator_col, q])

        if temp.empty:
            continue

        for enum_name, grp in temp.groupby(enumerator_col):
            n = len(grp)
            vc = grp[q].value_counts(dropna=True)

            if vc.empty:
                continue

            top_answer = vc.index[0]
            top_count = int(vc.iloc[0])
            top_share = top_count / n
            unique_answers = int(vc.shape[0])

            flag = (n >= min_n) and (top_share >= flag_threshold)

            results.append({
                "question_type": "single_select",
                "question": q,
                "enumerator": enum_name,
                "n_answers": n,
                "top_response": top_answer,
                "top_count": top_count,
                "top_share": round(top_share, 4),
                "unique_responses": unique_answers,
                "flag": "FLAG" if flag else ""
            })

    if results:
        return pd.DataFrame(results)

    return pd.DataFrame(columns=[
        "question_type", "question", "enumerator", "n_answers",
        "top_response", "top_count", "top_share", "unique_responses", "flag"
    ])


def analyze_multi_select(df, enumerator_col, multi_groups, min_n=10, flag_threshold=0.80):
    combo_results = []
    option_results = []

    for base_q, option_cols in multi_groups.items():
        existing = [c for c in option_cols if c in df.columns]
        if len(existing) < 2:
            continue

        temp = df[[enumerator_col] + existing].copy()
        temp = temp.dropna(subset=[enumerator_col])

        if temp.empty:
            continue

        temp["__combo__"] = build_multiselect_combo(temp, existing)

        for enum_name, grp in temp.groupby(enumerator_col):
            n = len(grp)
            vc = grp["__combo__"].value_counts(dropna=False)

            if vc.empty:
                continue

            top_combo = vc.index[0]
            top_count = int(vc.iloc[0])
            top_share = top_count / n
            unique_combos = int(vc.shape[0])

            flag = (n >= min_n) and (top_share >= flag_threshold)

            combo_results.append({
                "question_type": "multi_select_combo",
                "question": base_q,
                "enumerator": enum_name,
                "n_answers": n,
                "top_response": top_combo,
                "top_count": top_count,
                "top_share": round(top_share, 4),
                "unique_responses": unique_combos,
                "flag": "FLAG" if flag else ""
            })

            for col in existing:
                share = safe_numeric(grp[col]).fillna(0).mean()
                option_results.append({
                    "question": base_q,
                    "option_column": col,
                    "option_label": str(col).split("/", 1)[1].strip(),
                    "enumerator": enum_name,
                    "n_answers": n,
                    "selection_rate": round(float(share), 4),
                    "flag_high_option_use": "FLAG" if (n >= min_n and share >= flag_threshold) else ""
                })

    combo_df = pd.DataFrame(combo_results) if combo_results else pd.DataFrame(columns=[
        "question_type", "question", "enumerator", "n_answers",
        "top_response", "top_count", "top_share", "unique_responses", "flag"
    ])

    option_df = pd.DataFrame(option_results) if option_results else pd.DataFrame(columns=[
        "question", "option_column", "option_label",
        "enumerator", "n_answers", "selection_rate", "flag_high_option_use"
    ])

    return combo_df, option_df


def build_summary(single_df, multi_combo_df, multi_option_df):
    parts = []

    if not single_df.empty:
        s = single_df[single_df["flag"] == "FLAG"].groupby("enumerator").size().reset_index(name="single_flags")
        parts.append(s)

    if not multi_combo_df.empty:
        m = multi_combo_df[multi_combo_df["flag"] == "FLAG"].groupby("enumerator").size().reset_index(name="multi_combo_flags")
        parts.append(m)

    if not multi_option_df.empty:
        o = multi_option_df[multi_option_df["flag_high_option_use"] == "FLAG"].groupby("enumerator").size().reset_index(name="multi_option_flags")
        parts.append(o)

    if not parts:
        return pd.DataFrame(columns=["enumerator", "single_flags", "multi_combo_flags", "multi_option_flags", "total_flags"])

    summary = parts[0]
    for p in parts[1:]:
        summary = summary.merge(p, on="enumerator", how="outer")

    for c in ["single_flags", "multi_combo_flags", "multi_option_flags"]:
        if c not in summary.columns:
            summary[c] = 0

    summary[["single_flags", "multi_combo_flags", "multi_option_flags"]] = (
        summary[["single_flags", "multi_combo_flags", "multi_option_flags"]]
        .fillna(0)
        .astype(int)
    )

    summary["total_flags"] = (
        summary["single_flags"] + summary["multi_combo_flags"] + summary["multi_option_flags"]
    )

    summary = summary.sort_values(["total_flags", "single_flags", "multi_combo_flags"], ascending=False)
    return summary


def to_excel_download(summary_df, single_df, multi_combo_df, multi_option_df, groups_df):
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        single_df.to_excel(writer, sheet_name="single_select_flags", index=False)
        multi_combo_df.to_excel(writer, sheet_name="multi_combo_flags", index=False)
        multi_option_df.to_excel(writer, sheet_name="multi_option_rates", index=False)
        groups_df.to_excel(writer, sheet_name="detected_multi_groups", index=False)
    output.seek(0)
    return output


# =========================================================
# MAIN APP
# =========================================================
uploaded = st.file_uploader("Upload Excel or CSV file", type=["xlsx", "xls", "csv"])

if uploaded:
    try:
        file_bytes = uploaded.getvalue()
        df = read_file_cached(file_bytes, uploaded.name)
        st.success(f"File loaded successfully: {df.shape[0]} rows and {df.shape[1]} columns")

        guessed_enum = guess_column(df.columns.tolist(), DEFAULT_POSSIBLE_ENUMERATOR_NAMES)
        guessed_date = guess_column(df.columns.tolist(), DEFAULT_POSSIBLE_DATE_NAMES)
        guessed_province = guess_column(df.columns.tolist(), DEFAULT_POSSIBLE_PROVINCE_NAMES)
        guessed_district = guess_column(df.columns.tolist(), DEFAULT_POSSIBLE_DISTRICT_NAMES)

        st.subheader("Step 1: Review key columns")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            enumerator_col = st.selectbox(
                "Enumerator column",
                options=df.columns.tolist(),
                index=df.columns.tolist().index(guessed_enum) if guessed_enum in df.columns.tolist() else 0,
            )

        with c2:
            date_options = ["None"] + df.columns.tolist()
            date_default_index = date_options.index(guessed_date) if guessed_date in df.columns.tolist() else 0
            date_col_choice = st.selectbox("Interview date column", options=date_options, index=date_default_index)
            date_col = None if date_col_choice == "None" else date_col_choice

        with c3:
            province_options = ["None"] + df.columns.tolist()
            province_default_index = province_options.index(guessed_province) if guessed_province in df.columns.tolist() else 0
            province_col_choice = st.selectbox("Province column", options=province_options, index=province_default_index)
            province_col = None if province_col_choice == "None" else province_col_choice

        with c4:
            district_options = ["None"] + df.columns.tolist()
            district_default_index = district_options.index(guessed_district) if guessed_district in df.columns.tolist() else 0
            district_col_choice = st.selectbox("District column", options=district_options, index=district_default_index)
            district_col = None if district_col_choice == "None" else district_col_choice

        auto_multi_groups, multi_option_cols_list, multi_base_text_cols_list = detect_multiselect_groups_cached(df)
        multi_option_cols = set(multi_option_cols_list)
        multi_base_text_cols = set(multi_base_text_cols_list)

        excluded_from_single = set(multi_option_cols).union(set(multi_base_text_cols))

        metadata_cols = detect_metadata_columns_cached(
            df,
            enumerator_col,
            tuple(sorted(excluded_from_single))
        )

        for extra_col in [date_col, province_col, district_col]:
            if extra_col and extra_col not in metadata_cols:
                metadata_cols.append(extra_col)

        metadata_cols = sorted(list(set(metadata_cols)))

        single_candidates = detect_single_choice_candidates_cached(
            df=df,
            enumerator_col=enumerator_col,
            excluded_cols_tuple=tuple(sorted(excluded_from_single)),
            metadata_cols_tuple=tuple(sorted(metadata_cols))
        )

        st.subheader("Step 2: Review detected column groups")

        left_col, right_col, third_col = st.columns(3)

        with left_col:
            st.markdown("### Single-choice questions")
            st.caption("Columns treated as single-answer questions.")
            selected_single = st.multiselect(
                "Select single-choice questions",
                options=single_candidates,
                default=[]
            )

        with right_col:
            st.markdown("### Multiple-choice questions")
            st.caption("Detected from binary 0/1 option columns with the same question text before '/'.")
            selected_multi_keys = st.multiselect(
                "Select multiple-choice groups",
                options=sorted(auto_multi_groups.keys()),
                default=[]
            )

        with third_col:
            st.markdown("### Other / metadata")
            st.caption("These are usually used as filters.")
            selected_meta_filters = st.multiselect(
                "Choose additional metadata filters",
                options=[c for c in metadata_cols if c not in {date_col, province_col, district_col, enumerator_col}],
                default=[]
            )

        with st.expander("See detected multiple-choice groups"):
            groups_df = multi_groups_to_df(auto_multi_groups, multi_base_text_cols)
            st.dataframe(groups_df, use_container_width=True)

        with st.expander("See detected metadata columns"):
            meta_info = []
            for c in metadata_cols:
                s = summarize_column(df[c])
                meta_info.append({
                    "column": c,
                    "non_null": s["non_null"],
                    "unique_values": s["unique_values"],
                    "sample_values": s["sample_values"]
                })
            st.dataframe(pd.DataFrame(meta_info), use_container_width=True)

        st.subheader("Step 3: Set validation rules")

        r1, r2 = st.columns(2)

        with r1:
            min_n = st.number_input(
                "Minimum rows per enumerator",
                min_value=1,
                value=10,
                help="A flag is only applied if the enumerator has at least this many interviews for that question."
            )

        with r2:
            flag_threshold = st.slider(
                "Dominance threshold",
                min_value=0.50,
                max_value=1.00,
                value=0.80,
                step=0.01,
                help="If the most common response or combination reaches this share, the pattern is flagged."
            )

        st.info(
            f"""
**How these settings work**
- **Minimum rows per enumerator = {min_n}**
- **Dominance threshold = {flag_threshold:.0%}**

A flag appears when one answer pattern is used in at least **{flag_threshold:.0%}** of that enumerator's interviews for a question, and the minimum row rule is met.
"""
        )

        st.subheader("Step 4: Filters")

        f1, f2, f3, f4 = st.columns(4)

        with f1:
            enum_values = sorted(df[enumerator_col].dropna().astype(str).unique().tolist())
            selected_enumerators = st.multiselect("Filter by enumerator", options=enum_values, default=[])

        with f2:
            if province_col:
                province_values = sorted(df[province_col].dropna().astype(str).unique().tolist())
                selected_provinces = st.multiselect("Filter by province", options=province_values, default=[])
            else:
                selected_provinces = []

        with f3:
            if district_col:
                district_values = sorted(df[district_col].dropna().astype(str).unique().tolist())
                selected_districts = st.multiselect("Filter by district", options=district_values, default=[])
            else:
                selected_districts = []

        with f4:
            st.markdown("**Date range**")
            if date_col:
                parsed_dates = to_datetime_series(df[date_col])
                valid_dates = parsed_dates.dropna()

                if not valid_dates.empty:
                    min_date_available = valid_dates.min().date()
                    max_date_available = valid_dates.max().date()

                    use_date_filter = st.checkbox("Use interview date filter", value=False)

                    if use_date_filter:
                        from_date = st.date_input(
                            "From date",
                            value=min_date_available,
                            min_value=min_date_available,
                            max_value=max_date_available
                        )
                        to_date = st.date_input(
                            "To date",
                            value=max_date_available,
                            min_value=min_date_available,
                            max_value=max_date_available
                        )
                    else:
                        from_date = None
                        to_date = None
                else:
                    st.caption("No valid dates detected.")
                    from_date = None
                    to_date = None
            else:
                st.caption("No date column selected.")
                from_date = None
                to_date = None

        filter_values_dict = {}
        if selected_meta_filters:
            st.markdown("### Additional metadata filters")
            extra_cols = st.columns(min(3, len(selected_meta_filters)))
            for i, col in enumerate(selected_meta_filters):
                with extra_cols[i % len(extra_cols)]:
                    vals = sorted(df[col].dropna().astype(str).unique().tolist())
                    filter_values_dict[col] = st.multiselect(f"Filter: {col}", options=vals, default=[])

        if st.button("Run analysis", type="primary"):
            st.session_state["run_analysis"] = True
        if st.button("Clear results"):
            st.session_state["run_analysis"] = False

        if st.session_state.get("run_analysis", False):
            if date_col and from_date and to_date and from_date > to_date:
                st.error("From date cannot be after To date.")
                st.stop()

            selected_multi_groups = {k: auto_multi_groups[k] for k in selected_multi_keys}

            filtered_df = apply_filters(
                df=df,
                enumerator_col=enumerator_col,
                selected_enumerators=selected_enumerators,
                province_col=province_col,
                selected_provinces=selected_provinces,
                district_col=district_col,
                selected_districts=selected_districts,
                date_col=date_col,
                from_date=from_date,
                to_date=to_date,
                selected_filter_cols=selected_meta_filters,
                filter_values_dict=filter_values_dict
            )

            st.success(f"Analysis is using {filtered_df.shape[0]} rows after filters.")

            if len(selected_single) == 0 and len(selected_multi_keys) == 0:
                st.warning("Please select at least one single-choice question or one multiple-choice group.")
                st.stop()

            single_df = analyze_single_select(
                df=filtered_df,
                enumerator_col=enumerator_col,
                question_cols=selected_single,
                min_n=min_n,
                flag_threshold=flag_threshold
            )

            multi_combo_df, multi_option_df = analyze_multi_select(
                df=filtered_df,
                enumerator_col=enumerator_col,
                multi_groups=selected_multi_groups,
                min_n=min_n,
                flag_threshold=flag_threshold
            )

            summary_df = build_summary(single_df, multi_combo_df, multi_option_df)

            st.markdown("---")
            st.subheader("Results summary")

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Enumerators reviewed", int(filtered_df[enumerator_col].dropna().astype(str).nunique()))
            s2.metric("Flagged single-choice cases", int((single_df["flag"] == "FLAG").sum()) if not single_df.empty else 0)
            s3.metric("Flagged multi-choice combos", int((multi_combo_df["flag"] == "FLAG").sum()) if not multi_combo_df.empty else 0)
            s4.metric("Flagged option overuse cases", int((multi_option_df["flag_high_option_use"] == "FLAG").sum()) if not multi_option_df.empty else 0)

            st.markdown("### What the result columns mean")
            st.markdown("""
- **n_answers**: number of interviews that enumerator had for that question
- **top_response**: the most common answer or option combination
- **top_count**: how many times that top response appeared
- **top_share**: proportion of that top response
- **unique_responses**: how many different answers or combinations were used
- **selection_rate**: for one multiple-choice option, how often it was selected
- **FLAG**: passed both the minimum-row rule and the threshold
""")

            st.markdown("### Top suspicious enumerators")
            st.dataframe(summary_df, use_container_width=True)

            tab1, tab2, tab3, tab4, tab5 = st.tabs([
                "Flagged single-choice",
                "Flagged multi-choice combinations",
                "Flagged multi-choice options",
                "All results",
                "Detected groups"
            ])

            with tab1:
                flagged_single = (
                    single_df[single_df["flag"] == "FLAG"].sort_values(
                        ["top_share", "n_answers"], ascending=[False, False]
                    )
                    if not single_df.empty else single_df
                )
                st.dataframe(flagged_single, use_container_width=True)

            with tab2:
                flagged_multi_combo = (
                    multi_combo_df[multi_combo_df["flag"] == "FLAG"].sort_values(
                        ["top_share", "n_answers"], ascending=[False, False]
                    )
                    if not multi_combo_df.empty else multi_combo_df
                )
                st.dataframe(flagged_multi_combo, use_container_width=True)

            with tab3:
                flagged_multi_option = (
                    multi_option_df[multi_option_df["flag_high_option_use"] == "FLAG"].sort_values(
                        ["selection_rate", "n_answers"], ascending=[False, False]
                    )
                    if not multi_option_df.empty else multi_option_df
                )
                st.dataframe(flagged_multi_option, use_container_width=True)

            with tab4:
                st.markdown("#### All single-choice results")
                st.dataframe(single_df, use_container_width=True)

                st.markdown("#### All multi-choice combination results")
                st.dataframe(multi_combo_df, use_container_width=True)

                st.markdown("#### All multi-choice option results")
                st.dataframe(multi_option_df, use_container_width=True)

            with tab5:
                groups_df = multi_groups_to_df(auto_multi_groups, multi_base_text_cols)
                st.dataframe(groups_df, use_container_width=True)

            file_bytes_out = to_excel_download(
                summary_df=summary_df,
                single_df=single_df,
                multi_combo_df=multi_combo_df,
                multi_option_df=multi_option_df,
                groups_df=multi_groups_to_df(auto_multi_groups, multi_base_text_cols)
            )

            st.download_button(
                label="Download results as Excel",
                data=file_bytes_out,
                file_name="enumerator_pattern_check.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

    except Exception as e:
        st.error(f"Error: {e}")