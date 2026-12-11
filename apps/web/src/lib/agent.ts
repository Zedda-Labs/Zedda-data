// AutoSage Cortex — Proactive AI Agent
// Rule-based reasoning engine that generates contextual insights
// at every stage of the data science workflow.
// The agent is NOT a chatbot that waits for prompts — it proactively
// analyzes state changes and surfaces ranked, actionable suggestions.

import type {
  Project,
  DatasetProfile,
  CleaningResult,
  TrainingRun,
  ModelResult,
  ExplainabilityResult,
  DriftReport,
  AgentInsight,
  InsightType,
  InsightSeverity,
  StageId,
} from "./types";

// ============================================================
// INSIGHT GENERATORS
// ============================================================

function makeInsight(
  type: InsightType,
  severity: InsightSeverity,
  stage: StageId | "global",
  title: string,
  message: string,
  why: string,
  evidence: Record<string, any> = {},
  suggestedAction?: AgentInsight["suggestedAction"]
): Omit<AgentInsight, "id" | "createdAt" | "status"> {
  return {
    type,
    severity,
    stage,
    title,
    message,
    why,
    evidence,
    suggestedAction,
  };
}

// ============================================================
// PROFILE STAGE INSIGHTS
// ============================================================

export function generateProfileInsights(profile: DatasetProfile): Omit<AgentInsight, "id" | "createdAt" | "status">[] {
  const insights: Omit<AgentInsight, "id" | "createdAt" | "status">[] = [];

  // Overall quality
  if (profile.qualityScore < 50) {
    insights.push(
      makeInsight(
        "quality_warning",
        "critical",
        "profile",
        "Dataset quality is low",
        `Quality score is ${profile.qualityScore}/100. The dataset has significant issues that will impact model performance.`,
        "Low quality data leads to unreliable models. Common causes: missing values, duplicates, constant columns, or schema inconsistencies.",
        { qualityScore: profile.qualityScore, completeness: profile.overallCompleteness },
        {
          label: "Open Refine stage",
          action: "navigate",
          payload: { stage: "refine" },
        }
      )
    );
  } else if (profile.qualityScore < 75) {
    insights.push(
      makeInsight(
        "quality_warning",
        "warning",
        "profile",
        "Dataset quality is moderate",
        `Quality score is ${profile.qualityScore}/100. Some issues detected that may affect model performance.`,
        "Even moderate quality issues compound during training. Addressing them now prevents debugging later.",
        { qualityScore: profile.qualityScore }
      )
    );
  } else {
    insights.push(
      makeInsight(
        "best_practice",
        "info",
        "profile",
        "Dataset quality is high",
        `Quality score is ${profile.qualityScore}/100. The dataset is in good shape to proceed.`,
        "High-quality data means models will train faster and produce more reliable results.",
        { qualityScore: profile.qualityScore }
      )
    );
  }

  // Missing values per column
  const highMissingCols = profile.columns.filter(c => c.nullPct > 0.3);
  if (highMissingCols.length > 0) {
    insights.push(
      makeInsight(
        "cleaning_suggestion",
        "warning",
        "profile",
        `${highMissingCols.length} column(s) have over 30% missing values`,
        `Columns: ${highMissingCols.map(c => c.name).join(", ")}. Consider dropping these or using advanced imputation.`,
        "Columns with excessive missingness add noise and rarely contribute signal. Dropping them often improves model quality.",
        { columns: highMissingCols.map(c => ({ name: c.name, nullPct: c.nullPct })) },
        {
          label: "Drop high-missing columns",
          action: "apply_cleaning",
          payload: {
            steps: highMissingCols.map(c => ({
              type: "drop_column",
              column: c.name,
              reason: `${(c.nullPct * 100).toFixed(1)}% missing`,
            })),
          },
        }
      )
    );
  }

  // Constant columns
  const constantCols = profile.columns.filter(c => c.isConstant);
  if (constantCols.length > 0) {
    insights.push(
      makeInsight(
        "cleaning_suggestion",
        "warning",
        "profile",
        `${constantCols.length} constant column(s) detected`,
        `Columns: ${constantCols.map(c => c.name).join(", ")} have no variance and add no signal.`,
        "Constant columns cannot influence predictions and waste memory. They should be dropped before training.",
        { columns: constantCols.map(c => c.name) },
        {
          label: "Drop constant columns",
          action: "apply_cleaning",
          payload: {
            steps: constantCols.map(c => ({
              type: "drop_column",
              column: c.name,
              reason: "Constant column (no variance)",
            })),
          },
        }
      )
    );
  }

  // ID columns
  const idCols = profile.columns.filter(c => c.role === "id");
  if (idCols.length > 0) {
    insights.push(
      makeInsight(
        "cleaning_suggestion",
        "warning",
        "profile",
        `${idCols.length} ID column(s) detected`,
        `Columns: ${idCols.map(c => c.name).join(", ")} appear to be unique identifiers and should not be used as features.`,
        "ID columns leak row identity into the model and cause severe overfitting. They must be excluded from training.",
        { columns: idCols.map(c => c.name) },
        {
          label: "Drop ID columns",
          action: "apply_cleaning",
          payload: {
            steps: idCols.map(c => ({
              type: "drop_column",
              column: c.name,
              reason: "ID column — not a predictive feature",
            })),
          },
        }
      )
    );
  }

  // Free text columns
  const textCols = profile.columns.filter(c => c.role === "free_text");
  if (textCols.length > 0) {
    insights.push(
      makeInsight(
        "feature_suggestion",
        "info",
        "profile",
        `${textCols.length} free-text column(s) detected`,
        `Columns: ${textCols.map(c => c.name).join(", ")} contain free text. These need NLP features or should be dropped.`,
        "Free-text columns cannot be used directly by ML models. Options: drop, hash-encode, TF-IDF, or extract structured features.",
        { columns: textCols.map(c => c.name) }
      )
    );
  }

  // Duplicate rows
  if (profile.duplicateRowCount > 0) {
    insights.push(
      makeInsight(
        "cleaning_suggestion",
        "warning",
        "profile",
        `${profile.duplicateRowCount} duplicate rows found`,
        `${((profile.duplicateRowCount / profile.rowCount) * 100).toFixed(1)}% of rows are duplicates.`,
        "Duplicate rows bias the model toward repeated patterns and inflate training metrics unrealistically.",
        { count: profile.duplicateRowCount, pct: profile.duplicateRowCount / profile.rowCount },
        {
          label: "Remove duplicate rows",
          action: "apply_cleaning",
          payload: {
            steps: [
              {
                type: "remove_duplicates",
                reason: "Duplicate rows detected",
              },
            ],
          },
        }
      )
    );
  }

  // Target detection
  if (profile.detectedTargetColumn) {
    const target = profile.columns.find(c => c.name === profile.detectedTargetColumn);
    if (target) {
      insights.push(
        makeInsight(
          "best_practice",
          "info",
          "profile",
          `Detected target column: "${profile.detectedTargetColumn}"`,
          `This column was auto-identified as the prediction target (${profile.detectedProblemType} problem).`,
          "Target detection is based on column name, cardinality, and dtype. Verify this is correct before training.",
          { target: profile.detectedTargetColumn, problemType: profile.detectedProblemType, uniqueCount: target.uniqueCount }
        )
      );

      // Class imbalance check (classification only)
      if (profile.detectedProblemType === "classification" && target.topValues) {
        const total = target.topValues.reduce((s, v) => s + v.count, 0);
        if (total > 0) {
          const sorted = [...target.topValues].sort((a, b) => b.count - a.count);
          const maxPct = sorted[0].count / total;
          const minPct = sorted[sorted.length - 1].count / total;
          if (maxPct > 0.85) {
            insights.push(
              makeInsight(
                "imbalance_warning",
                "critical",
                "profile",
                "Severe class imbalance detected",
                `Class "${sorted[0].value}" makes up ${(maxPct * 100).toFixed(1)}% of the target. Minority class is only ${(minPct * 100).toFixed(1)}%.`,
                "Severe imbalance causes models to predict the majority class by default. Use class weighting, oversampling (SMOTE), or different metrics (PR-AUC instead of accuracy).",
                { distribution: target.topValues, maxPct, minPct }
              )
            );
          } else if (maxPct > 0.7) {
            insights.push(
              makeInsight(
                "imbalance_warning",
                "warning",
                "profile",
                "Moderate class imbalance detected",
                `Class "${sorted[0].value}" is ${(maxPct * 100).toFixed(1)}% of the target. Consider class weighting.`,
                "Moderate imbalance can still bias models. Use class_weight='balanced' in sklearn or monitor precision/recall per class.",
                { distribution: target.topValues, maxPct }
              )
            );
          }
        }
      }
    }
  } else {
    insights.push(
      makeInsight(
        "best_practice",
        "warning",
        "profile",
        "No target column detected",
        "AutoSage could not confidently identify a target column. The workflow will default to clustering or you can manually select one.",
        "Without a target, supervised learning isn't possible. Choose a column you want to predict, or proceed with unsupervised methods.",
        {}
      )
    );
  }

  // High correlations (potential multicollinearity / leakage)
  const highCorr = (profile.correlations || []).filter(c => Math.abs(c.value) > 0.85);
  if (highCorr.length > 0) {
    insights.push(
      makeInsight(
        "correlation_insight",
        "warning",
        "profile",
        `${highCorr.length} highly correlated feature pair(s) detected`,
        `Top pairs: ${highCorr.slice(0, 3).map(c => `${c.x} ↔ ${c.y} (${c.value.toFixed(2)})`).join(", ")}`,
        "Highly correlated features cause multicollinearity, which destabilizes linear models and inflates importance scores. Consider dropping one of each pair.",
        { pairs: highCorr }
      )
    );
  }

  // Target leakage (any feature correlated > 0.95 with target)
  if (profile.detectedTargetColumn) {
    const leakage = (profile.correlations || []).filter(
      c => (c.x === profile.detectedTargetColumn || c.y === profile.detectedTargetColumn) && Math.abs(c.value) > 0.95
    );
    if (leakage.length > 0) {
      insights.push(
        makeInsight(
          "leakage_warning",
          "critical",
          "profile",
          "Possible target leakage detected",
          `Feature(s) ${leakage.map(l => l.x === profile.detectedTargetColumn ? l.y : l.x).join(", ")} are extremely correlated with the target (> 0.95).`,
          "Near-perfect correlation with the target usually means the feature wouldn't be available at prediction time, or it's a derived version of the target. Including it causes unrealistic training scores.",
          { leaks: leakage }
        )
      );
    }
  }

  // Datetime columns
  if (profile.detectedDateTimeColumns.length > 0) {
    insights.push(
      makeInsight(
        "feature_suggestion",
        "info",
        "profile",
        `${profile.detectedDateTimeColumns.length} datetime column(s) detected`,
        `Columns: ${profile.detectedDateTimeColumns.join(", ")}. These can be used for time-series analysis or feature extraction.`,
        "Datetime columns enable feature engineering: day-of-week, month, hour, holidays, time-since-events. They also enable temporal train/test splits.",
        { columns: profile.detectedDateTimeColumns },
        {
          label: "Extract date parts",
          action: "apply_feature",
          payload: {
            steps: profile.detectedDateTimeColumns.map(c => ({
              op: "extract_date_parts",
              sourceColumns: [c],
              outputColumn: c,
              reason: "Extract temporal features",
            })),
          },
        }
      )
    );
  }

  return insights;
}

// ============================================================
// REFINE STAGE INSIGHTS
// ============================================================

export function generateRefineInsights(
  profile: DatasetProfile,
  cleaning?: CleaningResult
): Omit<AgentInsight, "id" | "createdAt" | "status">[] {
  const insights: Omit<AgentInsight, "id" | "createdAt" | "status">[] = [];

  if (!cleaning) {
    // suggest cleaning steps
    const steps: any[] = [];

    profile.columns.filter(c => c.isConstant).forEach(c => {
      steps.push({ type: "drop_column", column: c.name, reason: "Constant column" });
    });

    profile.columns.filter(c => c.role === "id").forEach(c => {
      steps.push({ type: "drop_column", column: c.name, reason: "ID column" });
    });

    profile.columns.filter(c => c.nullPct > 0.3).forEach(c => {
      steps.push({ type: "drop_column", column: c.name, reason: "Too many missing values" });
    });

    if (profile.duplicateRowCount > 0) {
      steps.push({ type: "remove_duplicates", reason: "Duplicate rows" });
    }

    profile.columns.filter(c => c.nullPct > 0 && c.nullPct < 0.3 && c.type === "float").forEach(c => {
      steps.push({
        type: "fill_missing",
        column: c.name,
        params: { strategy: "median" },
        reason: "Fill missing numeric values with median",
      });
    });

    profile.columns.filter(c => c.nullPct > 0 && c.nullPct < 0.3 && c.type === "categorical").forEach(c => {
      steps.push({
        type: "fill_missing",
        column: c.name,
        params: { strategy: "mode" },
        reason: "Fill missing categorical values with mode",
      });
    });

    if (steps.length > 0) {
      insights.push(
        makeInsight(
          "cleaning_suggestion",
          "info",
          "refine",
          `AutoSage recommends ${steps.length} cleaning step(s)`,
          `Run auto-cleaning to apply: ${steps.slice(0, 5).map(s => s.type.replace(/_/g, " ")).join(", ")}${steps.length > 5 ? `, +${steps.length - 5} more` : ""}.`,
          "These steps address quality issues detected during profiling. They are reversible — you can review and undo any step.",
          { stepCount: steps.length, steps },
          {
            label: "Run auto-cleaning",
            action: "auto_clean",
            payload: { steps },
          }
        )
      );
    } else {
      insights.push(
        makeInsight(
          "best_practice",
          "info",
          "refine",
          "No critical cleaning required",
          "The dataset is already in good shape. You can proceed to feature engineering.",
          "Skipping unnecessary cleaning preserves data fidelity and saves compute.",
          {}
        )
      );
    }
  } else {
    // cleaning was applied
    if (cleaning.afterQuality > cleaning.beforeQuality) {
      insights.push(
        makeInsight(
          "best_practice",
          "info",
          "refine",
          `Quality improved by ${cleaning.afterQuality - cleaning.beforeQuality} points`,
          `Before: ${cleaning.beforeQuality}/100 → After: ${cleaning.afterQuality}/100. ${cleaning.steps.length} step(s) applied.`,
          "Cleaning directly improves downstream model performance and reduces training failures.",
          { before: cleaning.beforeQuality, after: cleaning.afterQuality }
        )
      );
    }

    if (cleaning.beforeRowCount !== cleaning.afterRowCount) {
      insights.push(
        makeInsight(
          "quality_warning",
          "info",
          "refine",
          `${cleaning.beforeRowCount - cleaning.afterRowCount} row(s) removed`,
          `Dataset went from ${cleaning.beforeRowCount} to ${cleaning.afterRowCount} rows.`,
          "Row reduction affects training size. If too many rows were removed, consider more conservative cleaning.",
          { before: cleaning.beforeRowCount, after: cleaning.afterRowCount }
        )
      );
    }
  }

  return insights;
}

// ============================================================
// COMPOSE STAGE INSIGHTS
// ============================================================

export function generateComposeInsights(
  profile: DatasetProfile,
  featureSteps: any[]
): Omit<AgentInsight, "id" | "createdAt" | "status">[] {
  const insights: Omit<AgentInsight, "id" | "createdAt" | "status">[] = [];

  // Suggest feature engineering based on data types
  const numericCols = profile.columns.filter(c => c.type === "integer" || c.type === "float");
  const skewedCols = numericCols.filter(c => c.mean !== undefined && c.min !== undefined && c.min >= 0 && c.mean > c.median! * 1.5);

  if (skewedCols.length > 0) {
    insights.push(
      makeInsight(
        "feature_suggestion",
        "info",
        "compose",
        `${skewedCols.length} numeric column(s) are right-skewed`,
        `Columns: ${skewedCols.map(c => c.name).join(", ")} have mean > 1.5 × median, suggesting right-skew.`,
        "Log-transform reduces skew in positive-valued features, helping linear models and stabilizing variance.",
        { columns: skewedCols.map(c => c.name) },
        {
          label: "Apply log transforms",
          action: "apply_feature",
          payload: {
            steps: skewedCols.map(c => ({
              op: "log_transform",
              sourceColumns: [c.name],
              outputColumn: `${c.name}_log`,
              reason: "Reduce right-skew",
            })),
          },
        }
      )
    );
  }

  // Suggest interactions for highly correlated features
  if (profile.detectedTargetColumn) {
    const targetCorrs = (profile.correlations || []).filter(
      c => (c.x === profile.detectedTargetColumn || c.y === profile.detectedTargetColumn) && Math.abs(c.value) > 0.3
    );
    if (targetCorrs.length >= 2) {
      insights.push(
        makeInsight(
          "feature_suggestion",
          "info",
          "compose",
          "Consider interaction features",
          `${targetCorrs.length} features correlate with the target. Pairwise interactions may capture non-linear relationships.`,
          "Linear models can't capture feature interactions automatically. Multiplicative combinations help them.",
          { features: targetCorrs.map(c => c.x === profile.detectedTargetColumn ? c.y : c.x) }
        )
      );
    }
  }

  // Suggest date part extraction
  if (profile.detectedDateTimeColumns.length > 0 && !featureSteps.some(s => s.op === "extract_date_parts")) {
    insights.push(
      makeInsight(
        "feature_suggestion",
        "info",
        "compose",
        "Extract features from datetime columns",
        `Columns: ${profile.detectedDateTimeColumns.join(", ")} can be decomposed into year, month, day, day-of-week, hour.`,
        "Datetime decomposition reveals seasonality, weekly patterns, and trends that models can exploit.",
        { columns: profile.detectedDateTimeColumns },
        {
          label: "Extract date parts",
          action: "apply_feature",
          payload: {
            steps: profile.detectedDateTimeColumns.map(c => ({
              op: "extract_date_parts",
              sourceColumns: [c],
              outputColumn: c,
              reason: "Extract temporal features",
            })),
          },
        }
      )
    );
  }

  return insights;
}

// ============================================================
// DISCOVER STAGE INSIGHTS
// ============================================================

export function generateDiscoverInsights(profile: DatasetProfile): Omit<AgentInsight, "id" | "createdAt" | "status">[] {
  const insights: Omit<AgentInsight, "id" | "createdAt" | "status">[] = [];

  // Strongest correlations
  const strong = (profile.correlations || [])
    .filter(c => Math.abs(c.value) > 0.5 && c.x !== profile.detectedTargetColumn && c.y !== profile.detectedTargetColumn)
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
    .slice(0, 3);

  if (strong.length > 0) {
    insights.push(
      makeInsight(
        "correlation_insight",
        "info",
        "discover",
        "Strong feature correlations detected",
        `Top pairs: ${strong.map(c => `${c.x} ↔ ${c.y} (${c.value.toFixed(2)})`).join(", ")}`,
        "Strong inter-feature correlations indicate redundancy. PCA or feature selection can reduce dimensionality without losing signal.",
        { pairs: strong }
      )
    );
  }

  // Target correlations
  if (profile.detectedTargetColumn) {
    const targetCorrs = (profile.correlations || [])
      .filter(c => c.x === profile.detectedTargetColumn || c.y === profile.detectedTargetColumn)
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
      .slice(0, 5);

    if (targetCorrs.length > 0) {
      insights.push(
        makeInsight(
          "correlation_insight",
          "info",
          "discover",
          "Top features correlated with target",
          `${targetCorrs.map(c => {
            const feat = c.x === profile.detectedTargetColumn ? c.y : c.x;
            return `${feat} (${c.value.toFixed(2)})`;
          }).join(", ")}`,
          "Features most correlated with the target are usually the strongest predictors. Tree-based models will likely rank them as most important.",
          { features: targetCorrs }
        )
      );
    }
  }

  return insights;
}

// ============================================================
// TRAIN STAGE INSIGHTS
// ============================================================

export function generateTrainInsights(training: TrainingRun): Omit<AgentInsight, "id" | "createdAt" | "status">[] {
  const insights: Omit<AgentInsight, "id" | "createdAt" | "status">[] = [];

  const trained = training.models.filter(m => m.status === "trained");
  const failed = training.models.filter(m => m.status === "failed");

  if (failed.length > 0) {
    insights.push(
      makeInsight(
        "quality_warning",
        "warning",
        "train",
        `${failed.length} model(s) failed to train`,
        `Failed: ${failed.map(m => m.name).join(", ")}. Other models trained successfully.`,
        "Model failures often indicate insufficient data, incompatible feature types, or convergence issues. The failures don't affect other models.",
        { models: failed.map(m => m.name) }
      )
    );
  }

  // Overfit detection
  const overfit = trained.filter(m => m.isOverfit);
  if (overfit.length > 0) {
    insights.push(
      makeInsight(
        "overfit_warning",
        "warning",
        "train",
        `${overfit.length} model(s) show overfitting`,
        `Models: ${overfit.map(m => `${m.name} (train=${m.trainScore.toFixed(3)}, test=${m.testScore.toFixed(3)})`).join(", ")}`,
        "Overfitting means the model memorized training data. The train-test gap exceeds 15%. Try: regularization, more data, simpler model, or stronger cross-validation.",
        { models: overfit.map(m => ({ name: m.name, gap: m.trainScore - m.testScore })) }
      )
    );
  }

  // Underfit detection
  const underfit = trained.filter(m => m.isUnderfit);
  if (underfit.length > 0) {
    insights.push(
      makeInsight(
        "underfit_warning",
        "warning",
        "train",
        `${underfit.length} model(s) show underfitting`,
        `Models: ${underfit.map(m => m.name).join(", ")} scored below threshold on both train and test.`,
        "Underfitting means the model is too simple or features lack signal. Try: more features, more complex model, or reduce regularization.",
        { models: underfit.map(m => m.name) }
      )
    );
  }

  // Best model
  const best = trained.find(m => m.isBest);
  if (best) {
    const primaryMetric = training.problemType === "classification" ? "accuracy" : training.problemType === "regression" ? "r2" : "silhouette";
    const score = best.metrics[primaryMetric];
    insights.push(
      makeInsight(
        "model_recommendation",
        "info",
        "train",
        `Best model: ${best.name}`,
        `${best.name} achieved ${primaryMetric}=${score !== undefined ? score.toFixed(4) : "N/A"} on test set. CV: ${best.cvScore.toFixed(4)} ± ${best.cvStd.toFixed(4)}.`,
        "Best model selection is based on test set performance with cross-validation stability. Verify this aligns with your business metric.",
        { name: best.name, metric: primaryMetric, score, cvScore: best.cvScore, cvStd: best.cvStd },
        {
          label: "Open Interpret stage",
          action: "navigate",
          payload: { stage: "interpret" },
        }
      )
    );

    // Compare with second-best
    const sorted = [...trained].sort((a, b) => (b.metrics[primaryMetric] || 0) - (a.metrics[primaryMetric] || 0));
    if (sorted.length >= 2) {
      const second = sorted[1];
      const diff = (best.metrics[primaryMetric] || 0) - (second.metrics[primaryMetric] || 0);
      if (diff < 0.02) {
        insights.push(
          makeInsight(
            "model_recommendation",
            "info",
            "train",
            "Close call between top models",
            `${best.name} and ${second.name} are within ${diff.toFixed(4)} of each other. Consider interpretability, latency, and simplicity.`,
            "When models are statistically tied, prefer the simpler/faster one. Ensemble methods may also help.",
            { best: best.name, second: second.name, diff }
          )
        );
      }
    }
  }

  return insights;
}

// ============================================================
// INTERPRET STAGE INSIGHTS
// ============================================================

export function generateInterpretInsights(
  explainability: ExplainabilityResult,
  training: TrainingRun
): Omit<AgentInsight, "id" | "createdAt" | "status">[] {
  const insights: Omit<AgentInsight, "id" | "createdAt" | "status">[] = [];

  // Top feature
  if (explainability.featureImportance.length > 0) {
    const top = explainability.featureImportance[0];
    insights.push(
      makeInsight(
        "feature_suggestion",
        "info",
        "interpret",
        `Most important feature: ${top.feature}`,
        `"${top.feature}" contributes ${(top.importance * 100).toFixed(1)}% of the model's predictive signal.`,
        "Knowing the top feature helps with: model debugging, regulatory explanation, business insight, and feature pruning.",
        { feature: top.feature, importance: top.importance }
      )
    );

    // Low-importance features (candidates for removal)
    const low = explainability.featureImportance.filter(f => f.importance < 0.01);
    if (low.length > 0) {
      insights.push(
        makeInsight(
          "feature_suggestion",
          "info",
          "interpret",
          `${low.length} feature(s) have near-zero importance`,
          `Features: ${low.slice(0, 5).map(f => f.feature).join(", ")}${low.length > 5 ? `, +${low.length - 5} more` : ""} contribute almost nothing.`,
          "Removing low-importance features simplifies the model, reduces overfitting risk, and speeds up inference.",
          { features: low.map(f => f.feature) }
        )
      );
    }
  }

  // Confusion matrix analysis (classification)
  if (explainability.confusionMatrix) {
    const cm = explainability.confusionMatrix.matrix;
    const labels = explainability.confusionMatrix.labels;
    if (cm.length === 2 && labels.length === 2) {
      // binary: TN FP / FN TP
      const tn = cm[0][0];
      const fp = cm[0][1];
      const fn = cm[1][0];
      const tp = cm[1][1];
      const total = tn + fp + fn + tp;
      if (fn > tp) {
        insights.push(
          makeInsight(
            "bias_warning",
            "warning",
            "interpret",
            "Model misses more positives than it catches",
            `False Negatives (${fn}) > True Positives (${tp}). The model is biased toward predicting negative.`,
            "This is common in imbalanced datasets. Adjust the decision threshold upward or use class weighting.",
            { tn, fp, fn, tp }
          )
        );
      }
    }
  }

  return insights;
}

// ============================================================
// DEPLOY STAGE INSIGHTS
// ============================================================

export function generateDeployInsights(
  deployments: any[],
  training: TrainingRun
): Omit<AgentInsight, "id" | "createdAt" | "status">[] {
  const insights: Omit<AgentInsight, "id" | "createdAt" | "status">[] = [];

  const best = training.models.find(m => m.isBest);
  if (best && deployments.length === 0) {
    insights.push(
      makeInsight(
        "deployment_recommendation",
        "info",
        "deploy",
        `Deploy "${best.name}" to production`,
        `Best model is trained and ready. Deploy to generate a REST API endpoint and start monitoring.`,
        "Deployment is the bridge from prototype to production. AutoSage generates a versioned endpoint automatically.",
        { model: best.name, score: best.testScore },
        {
          label: "Deploy best model",
          action: "deploy",
          payload: { modelId: best.id },
        }
      )
    );
  }

  if (deployments.length > 0) {
    const active = deployments.filter(d => d.status === "active");
    insights.push(
      makeInsight(
        "deployment_recommendation",
        "info",
        "deploy",
        `${active.length} active deployment(s)`,
        `Latest: ${active[active.length - 1]?.modelName} v${active[active.length - 1]?.version}`,
        "Active deployments can be queried via REST API. Each version is preserved for rollback.",
        { count: active.length }
      )
    );
  }

  return insights;
}

// ============================================================
// MONITOR STAGE INSIGHTS
// ============================================================

export function generateMonitorInsights(
  driftReports: DriftReport[],
  deployments: any[]
): Omit<AgentInsight, "id" | "createdAt" | "status">[] {
  const insights: Omit<AgentInsight, "id" | "createdAt" | "status">[] = [];

  if (driftReports.length === 0 && deployments.length > 0) {
    insights.push(
      makeInsight(
        "drift_alert",
        "info",
        "monitor",
        "Run your first drift check",
        "Generate a drift report to compare production data against the training baseline.",
        "Drift detection is the first line of defense against silent model degradation. Run it weekly at minimum.",
        {},
        {
          label: "Generate drift report",
          action: "run_drift_check",
          payload: { level: "none" },
        }
      )
    );
  }

  const latest = driftReports[driftReports.length - 1];
  if (latest) {
    if (latest.driftDetected) {
      insights.push(
        makeInsight(
          "drift_alert",
          latest.retrainingRecommended ? "critical" : "warning",
          "monitor",
          latest.retrainingRecommended ? "Critical drift detected" : "Drift detected",
          latest.recommendation,
          "Drift means production data no longer matches training data. Predictions become unreliable even if the model code is unchanged.",
          { score: latest.overallDriftScore, recommendation: latest.recommendation }
        )
      );
    } else {
      insights.push(
        makeInsight(
          "best_practice",
          "info",
          "monitor",
          "No drift detected",
          "Production data still matches the training distribution. Model performance is likely stable.",
          "Continue monitoring regularly. Set up automated drift checks to catch issues early.",
          { score: latest.overallDriftScore }
        )
      );
    }

    // Top drifted features
    const drifted = latest.featureDrift.filter(f => f.driftLevel !== "none").sort((a, b) => b.psi - a.psi);
    if (drifted.length > 0) {
      insights.push(
        makeInsight(
          "drift_alert",
          "info",
          "monitor",
          `Top drifted feature: ${drifted[0].feature}`,
          `${drifted[0].feature} has PSI=${drifted[0].psi.toFixed(4)} (${drifted[0].driftLevel} drift). ${drifted.length} feature(s) total show drift.`,
          "Feature-level drift pinpoints which inputs are changing. This often reveals upstream data pipeline issues or behavioral shifts.",
          { feature: drifted[0].feature, psi: drifted[0].psi, count: drifted.length }
        )
      );
    }
  }

  return insights;
}

// ============================================================
// GLOBAL INSIGHTS (cross-stage)
// ============================================================

export function generateGlobalInsights(project: Project): Omit<AgentInsight, "id" | "createdAt" | "status">[] {
  const insights: Omit<AgentInsight, "id" | "createdAt" | "status">[] = [];

  // Workflow progress
  const stageOrder: StageId[] = ["source", "profile", "refine", "compose", "discover", "train", "interpret", "deploy", "monitor", "evolve"];
  const completed = project.stages.filter(s => s.status === "completed").length;
  const currentIdx = stageOrder.indexOf(project.currentStage);

  if (currentIdx >= 0 && currentIdx < stageOrder.length - 1) {
    const next = stageOrder[currentIdx + 1];
    insights.push(
      makeInsight(
        "best_practice",
        "info",
        "global",
        `Next step: ${next}`,
        `You've completed ${completed}/${stageOrder.length} stages. Continue to "${next}" to keep momentum.`,
        "Each stage depends on the previous one. Skipping stages risks data leakage and unreliable models.",
        { completed, total: stageOrder.length, next }
      )
    );
  }

  return insights;
}

// ============================================================
// MAIN AGENT FUNCTION — generate insights for current state
// ============================================================

export function generateAllInsights(project: Project): Omit<AgentInsight, "id" | "createdAt" | "status">[] {
  const all: Omit<AgentInsight, "id" | "createdAt" | "status">[] = [];

  if (project.profile) {
    all.push(...generateProfileInsights(project.profile));
  }
  if (project.profile) {
    all.push(...generateRefineInsights(project.profile, project.cleaning));
  }
  if (project.profile) {
    all.push(...generateComposeInsights(project.profile, project.featureSteps || []));
  }
  if (project.profile) {
    all.push(...generateDiscoverInsights(project.profile));
  }
  if (project.trainingRun) {
    all.push(...generateTrainInsights(project.trainingRun));
  }
  if (project.explainability) {
    const first = Object.values(project.explainability)[0];
    if (first && project.trainingRun) {
      all.push(...generateInterpretInsights(first, project.trainingRun));
    }
  }
  if (project.trainingRun && (project.deployments.length > 0 || project.trainingRun.bestModelId)) {
    all.push(...generateDeployInsights(project.deployments, project.trainingRun));
  }
  if (project.driftReports.length > 0 || project.deployments.length > 0) {
    all.push(...generateMonitorInsights(project.driftReports, project.deployments));
  }

  all.push(...generateGlobalInsights(project));

  // Sort by severity (critical > warning > info) then by stage order
  const severityRank = { critical: 0, warning: 1, info: 2 };
  all.sort((a, b) => {
    if (severityRank[a.severity] !== severityRank[b.severity]) {
      return severityRank[a.severity] - severityRank[b.severity];
    }
    return 0;
  });

  return all;
}

// ============================================================
// CHAT ASSISTANT — context-aware Q&A
// ============================================================

export function answerQuestion(
  question: string,
  project: Project
): string {
  const q = question.toLowerCase().trim();

  // Context-aware answers
  if (q.match(/^(hi|hello|hey)/)) {
    return `Hi! I'm AutoSage's Cortex. I'm analyzing your project "${project.name}" continuously. Ask me anything about your dataset, models, or workflow — or check the Insights panel for proactive observations I've already surfaced.`;
  }

  if (q.includes("dataset") || q.includes("data") && (q.includes("about") || q.includes("what") || q.includes("summary"))) {
    if (!project.profile) {
      return "No dataset has been profiled yet. Upload a dataset in the Source stage to begin.";
    }
    const p = project.profile;
    return `Your dataset "${project.source?.name}" has ${p.rowCount.toLocaleString()} rows × ${p.colCount} columns. Quality score: ${p.qualityScore}/100. Completeness: ${(p.overallCompleteness * 100).toFixed(1)}%. ${p.duplicateRowCount} duplicate rows, ${p.totalNullCells} missing cells. Detected target: "${p.detectedTargetColumn || "none"}" (${p.detectedProblemType || "unknown"} problem).`;
  }

  if (q.includes("missing") || q.includes("null") || q.includes("nan")) {
    if (!project.profile) return "Profile the dataset first.";
    const cols = project.profile.columns.filter(c => c.nullCount > 0).sort((a, b) => b.nullPct - a.nullPct);
    if (cols.length === 0) return "No missing values detected. The dataset is complete.";
    return `${cols.length} columns have missing values. Top 3: ${cols.slice(0, 3).map(c => `${c.name} (${(c.nullPct * 100).toFixed(1)}%)`).join(", ")}. Run auto-cleaning in the Refine stage to fix these.`;
  }

  if (q.includes("quality")) {
    if (!project.profile) return "No profile available yet.";
    return `Dataset quality score is ${project.profile.qualityScore}/100. Completeness: ${(project.profile.overallCompleteness * 100).toFixed(1)}%. ${project.profile.duplicateRowCount} duplicates, ${project.profile.columns.filter(c => c.isConstant).length} constant columns.`;
  }

  if (q.includes("target")) {
    if (!project.profile) return "No profile available.";
    return `Detected target column: "${project.profile.detectedTargetColumn || "none"}". Problem type: ${project.profile.detectedProblemType || "unknown"}. You can override this in the Train stage.`;
  }

  if (q.includes("best model") || q.includes("which model") || q.includes("recommend")) {
    if (!project.trainingRun) return "No models trained yet. Visit the Train stage to run AutoML.";
    const best = project.trainingRun.models.find(m => m.isBest);
    if (!best) return "No best model selected.";
    const metric = project.trainingRun.problemType === "classification" ? "accuracy" : project.trainingRun.problemType === "regression" ? "r2" : "silhouette";
    return `Best model: ${best.name}. ${metric} = ${best.metrics[metric]?.toFixed(4)}. Cross-validation: ${best.cvScore.toFixed(4)} ± ${best.cvStd.toFixed(4)}. Train-test gap: ${(best.trainScore - best.testScore).toFixed(4)} (${best.isOverfit ? "overfit" : best.isUnderfit ? "underfit" : "well-generalized"}).`;
  }

  if (q.includes("accuracy") || q.includes("performance") || q.includes("score")) {
    if (!project.trainingRun) return "No training run yet.";
    const best = project.trainingRun.models.find(m => m.isBest);
    if (!best) return "No best model yet.";
    return `Best model performance: ${JSON.stringify(best.metrics, null, 2)}`;
  }

  if (q.includes("important feature") || q.includes("feature importance") || q.includes("most important")) {
    if (!project.explainability) return "Run the Interpret stage first.";
    const first = Object.values(project.explainability)[0];
    if (!first || first.featureImportance.length === 0) return "No feature importance data available.";
    return `Top 5 features by importance:\n${first.featureImportance.slice(0, 5).map((f, i) => `${i + 1}. ${f.feature}: ${(f.importance * 100).toFixed(2)}%`).join("\n")}`;
  }

  if (q.includes("overfit") || q.includes("underfit")) {
    if (!project.trainingRun) return "No training run yet.";
    const over = project.trainingRun.models.filter(m => m.isOverfit);
    const under = project.trainingRun.models.filter(m => m.isUnderfit);
    return `${over.length} model(s) overfit: ${over.map(m => m.name).join(", ") || "none"}. ${under.length} model(s) underfit: ${under.map(m => m.name).join(", ") || "none"}.`;
  }

  if (q.includes("drift")) {
    if (project.driftReports.length === 0) return "No drift reports yet. Run the Monitor stage.";
    const latest = project.driftReports[project.driftReports.length - 1];
    return `Latest drift report: score ${latest.overallDriftScore.toFixed(2)}, ${latest.driftDetected ? "drift detected" : "no drift"}. ${latest.recommendation}`;
  }

  if (q.includes("deploy")) {
    if (project.deployments.length === 0) return "No deployments yet. Visit the Deploy stage.";
    return `${project.deployments.length} deployment(s). Latest: ${project.deployments[project.deployments.length - 1].modelName} v${project.deployments[project.deployments.length - 1].version}. Endpoint: ${project.deployments[project.deployments.length - 1].endpoint}`;
  }

  if (q.includes("next") || q.includes("what should i do")) {
    const stageOrder: StageId[] = ["source", "profile", "refine", "compose", "discover", "train", "interpret", "deploy", "monitor", "evolve"];
    const idx = stageOrder.indexOf(project.currentStage);
    const next = stageOrder[Math.min(idx + 1, stageOrder.length - 1)];
    return `You're on the "${project.currentStage}" stage. Next: "${next}". Check the Insights panel for specific suggestions on what to do there.`;
  }

  if (q.includes("explain") && q.includes("chart")) {
    return "Each chart in AutoSage has an AI explanation panel. Hover over a chart to see insights, or check the Insights panel for related observations.";
  }

  if (q.includes("why") && (q.includes("low") || q.includes("bad") || q.includes("poor"))) {
    if (!project.trainingRun) return "Train a model first.";
    const best = project.trainingRun.models.find(m => m.isBest);
    if (!best) return "No best model.";
    const reasons: string[] = [];
    if (best.isUnderfit) reasons.push("model is too simple for the data");
    if (best.isOverfit) reasons.push("model is overfit (memorized training data)");
    if (project.profile && project.profile.qualityScore < 60) reasons.push("dataset quality is low");
    if (project.profile && project.profile.overallCompleteness < 0.9) reasons.push("dataset has significant missing values");
    if (project.profile && project.profile.detectedProblemType === "classification") {
      const t = project.profile.columns.find(c => c.name === project.profile?.detectedTargetColumn);
      if (t && t.topValues) {
        const total = t.topValues.reduce((s, v) => s + v.count, 0);
        const maxPct = Math.max(...t.topValues.map(v => v.count)) / total;
        if (maxPct > 0.7) reasons.push("target is imbalanced");
      }
    }
    return reasons.length > 0 ? `Possible reasons: ${reasons.join("; ")}.` : "Performance looks reasonable. Try feature engineering or a more complex model for further improvements.";
  }

  if (q.includes("should") && q.includes("remove") && q.includes("column")) {
    if (!project.profile) return "Profile the dataset first.";
    const remove: string[] = [];
    project.profile.columns.forEach(c => {
      if (c.role === "id") remove.push(`${c.name} (ID column)`);
      else if (c.isConstant) remove.push(`${c.name} (constant)`);
      else if (c.nullPct > 0.5) remove.push(`${c.name} (>50% missing)`);
    });
    return remove.length > 0 ? `Consider removing: ${remove.join(", ")}.` : "No columns need removal based on current analysis.";
  }

  if (q.includes("sql")) {
    if (!project.profile) return "No dataset available.";
    const cols = project.profile.columns.slice(0, 5).map(c => c.name);
    const table = project.source?.name?.replace(/\.[^.]+$/, "") || "data";
    return `Sample SQL:\n\`\`\`sql\nSELECT ${cols.join(", ")}, COUNT(*) as cnt\nFROM ${table}\nGROUP BY ${cols.join(", ")}\nORDER BY cnt DESC\nLIMIT 10;\n\`\`\``;
  }

  if (q.includes("python") || q.includes("code")) {
    return "I can generate Python code for you. Visit the Discover or Train stages and click 'Generate Code' on any analysis.";
  }

  if (q.includes("help") || q.includes("what can you")) {
    return `I can answer questions about:
• Dataset summary, missing values, quality
• Target detection and problem type
• Model performance, best model selection
• Feature importance and explanations
• Overfitting/underfitting diagnosis
• Drift and monitoring status
• Deployment status and next steps
• SQL and Python code generation

Ask me anything specific to your current project state.`;
  }

  // Default: surface relevant insights
  const insights = generateAllInsights(project).slice(0, 3);
  if (insights.length > 0) {
    return `Based on your current state, here are the top observations:\n\n${insights.map(i => `• [${i.severity.toUpperCase()}] ${i.title}: ${i.message}`).join("\n\n")}`;
  }

  return "I'm analyzing your project. Try asking about: dataset summary, missing values, target column, best model, feature importance, drift, or what to do next.";
}
