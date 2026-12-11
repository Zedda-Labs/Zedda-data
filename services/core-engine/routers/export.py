"""
AutoSage Core Engine — Export Router
Generates a standalone Python script for the trained pipeline.
Zero Vendor Lock-in: Users can run the script without AutoSage.
"""

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import PlainTextResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from database import get_db
from models.orm_models import Project, Dataset, TrainingRun, ModelArtifact, Deployment
from services.code_export_service import generate_python_script
from schemas import ExportCodeResponse

router = APIRouter(prefix="/api/v1/export", tags=["Export"])


@router.get("/projects/{project_id}/python", response_class=PlainTextResponse)
async def export_python_script(
    project_id: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Export a complete, standalone Python script for the best trained model pipeline.
    The script can be run in any Python environment or Jupyter Notebook.
    """
    # Load project
    project = await db.get(Project, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Load the most recent completed training run
    runs_result = await db.execute(
        select(TrainingRun)
        .where(TrainingRun.project_id == project_id)
        .where(TrainingRun.status == "completed")
        .order_by(TrainingRun.completed_at.desc())
    )
    run = runs_result.scalars().first()
    if not run:
        raise HTTPException(status_code=404, detail="No completed training run found. Train a model first.")

    # Load best model artifact
    if not run.best_model_id:
        raise HTTPException(status_code=404, detail="No best model identified in this training run.")

    best_model = await db.get(ModelArtifact, run.best_model_id)
    if not best_model:
        raise HTTPException(status_code=404, detail="Best model artifact not found.")

    # Load the raw dataset
    raw_dataset_result = await db.execute(
        select(Dataset)
        .where(Dataset.project_id == project_id)
        .where(Dataset.stage == "raw")
        .order_by(Dataset.created_at.asc())
    )
    raw_dataset = raw_dataset_result.scalars().first()

    # Load latest processed datasets (cleaning / feature engineering)
    clean_dataset_result = await db.execute(
        select(Dataset)
        .where(Dataset.project_id == project_id)
        .where(Dataset.stage.in_(["clean", "features"]))
        .order_by(Dataset.created_at.desc())
    )
    processed_datasets = clean_dataset_result.scalars().all()
    latest_processed = processed_datasets[0] if processed_datasets else None

    cleaning_steps = []
    feature_steps = []
    if latest_processed and latest_processed.cleaning_log_json:
        cleaning_steps = latest_processed.cleaning_log_json.get("steps", [])
        feature_steps = latest_processed.cleaning_log_json.get("feature_steps", [])

    # Detect numeric and categorical columns from active profiled dataset
    profile_source = latest_processed if (latest_processed and latest_processed.profile_json) else raw_dataset
    numeric_cols = []
    categorical_cols = []
    if profile_source and profile_source.profile_json:
        profile = profile_source.profile_json
        for col in profile.get("columns", []):
            if col.get("name") in (run.feature_columns or []):
                if col.get("type") in ("integer", "float"):
                    numeric_cols.append(col["name"])
                elif col.get("type") in ("categorical", "text", "boolean"):
                    categorical_cols.append(col["name"])

    # Generate the Python script
    script = generate_python_script(
        project_name=project.name,
        filename=raw_dataset.original_filename if raw_dataset else "dataset.csv",
        file_format=raw_dataset.format if raw_dataset else "csv",
        cleaning_steps=cleaning_steps,
        feature_steps=feature_steps,
        target_column=run.target_column or "",
        feature_columns=run.feature_columns or [],
        problem_type=run.problem_type,
        best_model_name=best_model.name,
        best_model_metrics=best_model.metrics_json or {},
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
    )

    filename = f"autosage_pipeline_{project.name.lower().replace(' ', '_')}.py"
    return PlainTextResponse(
        content=script,
        media_type="text/plain",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )
