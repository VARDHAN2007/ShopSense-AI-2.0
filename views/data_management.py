"""Dataset upload, import status, attribution, and history."""

from __future__ import annotations

import logging
from typing import Any, Dict

import pandas as pd
import streamlit as st

from services.dataset_import_service import DatasetImportError

LOGGER = logging.getLogger(__name__)


OPEN_FOOD_FACTS_DATA = "https://world.openfoodfacts.org/data"
OPEN_FOOD_FACTS_LICENSE = "https://opendatacommons.org/licenses/odbl/1.0/"
OPEN_FOOD_FACTS_IMAGES_LICENSE = "https://creativecommons.org/licenses/by-sa/3.0/"


def _show_import_result(result: Dict[str, Any]) -> None:
    st.success(
        f"Imported {result['successful']} record(s): {result['inserted']} new, "
        f"{result['updated']} updated. Skipped: {result['skipped']}; "
        f"invalid: {result['invalid']}."
    )


def render_admin_section(engine) -> None:
    """Render the dataset manager inside the existing Session & system status expander."""
    st.divider()
    st.markdown("#### Product dataset management")
    repository = engine.repository
    imports = repository.get_dataset_imports()
    latest = imports[0] if imports else {}

    metrics = st.columns(3)
    metrics[0].metric("Database products", repository.count_products())
    metrics[1].metric("Active catalog", len(engine.df))
    metrics[2].metric("Last import successful", latest.get("successful", 0))
    st.caption(f"Last import: {latest.get('imported_at') or 'Never'}")
    if latest:
        st.caption(
            f"File: {latest['filename']} · Source: {latest['source']} · "
            f"License: {latest['license']} · Skipped: {latest['skipped']} · "
            f"Invalid: {latest['invalid']}"
        )
        for error in latest.get("errors") or []:
            st.warning(error)

    st.markdown(
        "Suggested open dataset: "
        f"[Open Food Facts exports]({OPEN_FOOD_FACTS_DATA}) · "
        f"[ODbL 1.0]({OPEN_FOOD_FACTS_LICENSE}) · "
        f"[Image CC BY-SA 3.0]({OPEN_FOOD_FACTS_IMAGES_LICENSE})"
    )
    st.caption(
        "Open Food Facts exports are large; use its filtered CSV export for a manageable subset. "
        "Fields such as price, rating, and reviews may be absent and are never filled with estimates. "
        "Review the dataset terms and record the correct source/license for every import."
    )

    csv_file = st.file_uploader("Upload product CSV / TSV", type=["csv", "tsv"], key="dataset_csv_upload")
    json_file = st.file_uploader("Upload product JSON", type=["json"], key="dataset_json_upload")
    source = st.text_input("Dataset source / attribution", placeholder="For example: Open Food Facts")
    license_name = st.text_input("Dataset license", placeholder="For example: ODbL 1.0")
    source_url = st.text_input("Source URL", placeholder=OPEN_FOOD_FACTS_DATA)
    image_usage_permitted = st.checkbox(
        "I have verified that the dataset license permits displaying its product image URLs.",
        value=False,
    )

    col_csv, col_json = st.columns(2)
    with col_csv:
        import_csv = st.button(
            "Import CSV",
            disabled=csv_file is None,
            key="import_product_csv",
            use_container_width=True,
        )
    with col_json:
        import_json = st.button(
            "Import JSON",
            disabled=json_file is None,
            key="import_product_json",
            use_container_width=True,
        )

    if import_csv or import_json:
        if not source.strip() or not license_name.strip():
            st.error("Enter the dataset source and license before importing.")
        else:
            uploaded = csv_file if import_csv else json_file
            importer = engine.dataset_import
            try:
                with st.spinner(f"Validating and importing {uploaded.name}..."):
                    arguments = {
                        "filename": uploaded.name,
                        "source": source,
                        "license_name": license_name,
                        "source_url": source_url,
                        "image_usage_permitted": image_usage_permitted,
                    }
                    if import_csv:
                        result = importer.import_csv(uploaded, **arguments)
                    else:
                        result = importer.import_json(uploaded, **arguments)
                    engine.refresh()
                _show_import_result(result)
            except DatasetImportError as exc:
                st.error(str(exc))
            except Exception as exc:
                LOGGER.exception("Dataset import failed for %s", uploaded.name)
                st.error(f"Dataset import failed ({type(exc).__name__}). Check server logs for details.")

    if imports:
        st.markdown("##### Import history")
        history = pd.DataFrame(
            [
                {
                    "Imported at": item["imported_at"],
                    "Filename": item["filename"],
                    "Source": item["source"],
                    "License": item["license"],
                    "Total": item["total_records"],
                    "Successful": item["successful"],
                    "Skipped": item["skipped"],
                    "Invalid": item["invalid"],
                }
                for item in imports
            ]
        )
        st.dataframe(history, use_container_width=True, hide_index=True)
