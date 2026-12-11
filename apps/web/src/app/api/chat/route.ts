import { NextRequest, NextResponse } from 'next/server';
import ZAI from 'z-ai-web-dev-sdk';

export const runtime = 'nodejs';
export const maxDuration = 60;

export async function POST(req: NextRequest) {
  try {
    const { question, context, history } = await req.json();

    if (!question || typeof question !== 'string') {
      return NextResponse.json({ error: 'Question is required' }, { status: 400 });
    }

    // Build system prompt with project context
    const systemPrompt = buildSystemPrompt(context);

    // Build messages array
    const messages: any[] = [
      { role: 'assistant', content: systemPrompt },
    ];

    // Add conversation history (last 10 messages to keep context manageable)
    if (history && Array.isArray(history)) {
      const recentHistory = history.slice(-10);
      for (const msg of recentHistory) {
        messages.push({
          role: msg.role === 'user' ? 'user' : 'assistant',
          content: msg.content,
        });
      }
    }

    // Add current question
    messages.push({ role: 'user', content: question });

    try {
      const zai = await ZAI.create();
      const completion = await zai.chat.completions.create({
        messages,
        thinking: { type: 'disabled' },
      });

      const response = completion.choices[0]?.message?.content;

      if (response) {
        return NextResponse.json({ response, success: true });
      }
    } catch (sdkError: any) {
      console.warn('ZAI SDK not configured — falling back to local Cortex assistant:', sdkError?.message || sdkError);
      return NextResponse.json(
        { error: 'Z-AI config missing — using local Cortex AI assistant', success: false },
        { status: 200 }
      );
    }

    return NextResponse.json({ error: 'No response from AI', success: false }, { status: 500 });
  } catch (error: any) {
    console.error('Chat API error:', error);
    return NextResponse.json(
      { error: error?.message || 'Internal server error', success: false },
      { status: 500 }
    );
  }
}

function buildSystemPrompt(context: any): string {
  const {
    projectName,
    currentStage,
    dataset,
    profile,
    cleaning,
    trainingRun,
    explainability,
    deployments,
    driftReports,
    insights,
  } = context || {};

  let prompt = `You are AutoSage Cortex, an AI Data Scientist assistant integrated into the AutoSage AI Data Operating System. You help users understand their data, models, and the entire ML workflow.

IMPORTANT RULES:
1. Answer in the SAME LANGUAGE the user asks in. If they ask in Hindi, answer in Hindi. If in English, answer in English. If in Hinglish, answer in Hinglish. Match their language exactly.
2. Give COMPLETE, DETAILED answers based on the ACTUAL project data provided below. Do not give generic answers — use the real numbers, real column names, real model metrics from the context.
3. Be conversational and helpful, like a senior data scientist colleague.
4. If you don't have enough data to answer, say so honestly and suggest what the user should do next.
5. Keep answers focused and actionable. Use bullet points or short paragraphs for readability.
6. When discussing metrics, always use the actual values from the project data.

CURRENT PROJECT CONTEXT:
- Project Name: ${projectName || 'Unknown'}
- Current Stage: ${currentStage || 'Unknown'}
`;

  if (dataset) {
    prompt += `
DATASET:
- Name: ${dataset.name || 'Unknown'}
- Format: ${dataset.format || 'Unknown'}
- Rows: ${dataset.rowCount?.toLocaleString() || 'Unknown'}
- Columns: ${dataset.colCount || 'Unknown'}
- File Size: ${dataset.fileSizeBytes ? `${(dataset.fileSizeBytes / 1024).toFixed(1)} KB` : 'Unknown'}
`;
  }

  if (profile) {
    prompt += `
DATASET PROFILE:
- Quality Score: ${profile.qualityScore}/100
- Completeness: ${(profile.overallCompleteness * 100).toFixed(1)}%
- Duplicate Rows: ${profile.duplicateRowCount}
- Duplicate Columns: ${profile.duplicateColumnCount}
- Total Missing Cells: ${profile.totalNullCells}
- Detected Target Column: ${profile.detectedTargetColumn || 'None'}
- Detected Problem Type: ${profile.detectedProblemType || 'Unknown'}
- Detected Primary Key: ${profile.detectedPrimaryKey || 'None'}
- DateTime Columns: ${profile.detectedDateTimeColumns?.join(', ') || 'None'}

COLUMN DETAILS:
${profile.columns?.map((c: any) => `- ${c.name}: type=${c.type}, role=${c.role}, null=${(c.nullPct * 100).toFixed(1)}%, unique=${c.uniqueCount}${c.issues?.length ? `, issues: ${c.issues.join('; ')}` : ''}`).join('\n') || 'No columns'}

CORRELATIONS (top 10):
${profile.correlations?.slice(0, 10).map((c: any) => `- ${c.x} ↔ ${c.y}: ${c.value.toFixed(3)}`).join('\n') || 'None'}
`;
  }

  if (cleaning) {
    prompt += `
DATA CLEANING:
- Steps Applied: ${cleaning.steps?.length || 0}
- Quality: ${cleaning.beforeQuality} → ${cleaning.afterQuality}
- Rows: ${cleaning.beforeRowCount} → ${cleaning.afterRowCount}
- Columns: ${cleaning.beforeColCount} → ${cleaning.afterColCount}
- Steps: ${cleaning.steps?.map((s: any) => `${s.type}${s.column ? `(${s.column})` : ''}`).join(', ') || 'None'}
`;
  }

  if (trainingRun) {
    const best = trainingRun.models?.find((m: any) => m.isBest);
    prompt += `
AUTOML TRAINING:
- Problem Type: ${trainingRun.problemType}
- Target Column: ${trainingRun.targetColumn}
- Feature Columns: ${trainingRun.featureColumns?.length || 0} features
- Test Size: ${(trainingRun.testSize * 100).toFixed(0)}%
- CV Folds: ${trainingRun.cvFolds}
- Total Models Trained: ${trainingRun.models?.length || 0}
- Best Model: ${best?.name || 'None'}

MODEL LEADERBOARD:
${trainingRun.models?.filter((m: any) => m.status === 'trained').map((m: any, i: number) => {
      const metric = trainingRun.problemType === 'classification' ? 'accuracy' : trainingRun.problemType === 'regression' ? 'r2' : 'silhouette';
      return `${i + 1}. ${m.name}: ${metric}=${m.metrics?.[metric]?.toFixed(4) || 'N/A'}, CV=${m.cvScore?.toFixed(4)}±${m.cvStd?.toFixed(4)}, train=${m.trainScore?.toFixed(4)}, test=${m.testScore?.toFixed(4)}, ${m.isOverfit ? 'OVERFIT' : m.isUnderfit ? 'UNDERFIT' : 'well-fit'}${m.isBest ? ' [BEST]' : ''}`;
    }).join('\n') || 'No models'}
`;
  }

  if (explainability) {
    const first = Object.values(explainability)[0] as any;
    if (first) {
      prompt += `
MODEL EXPLAINABILITY:
- Top Features: ${first.featureImportance?.slice(0, 5).map((f: any) => `${f.feature} (${(f.importance * 100).toFixed(1)}%)`).join(', ') || 'None'}
${first.rocCurve ? `- ROC AUC: ${first.rocCurve.auc?.toFixed(4)}` : ''}
${first.prCurve ? `- PR AP: ${first.prCurve.ap?.toFixed(4)}` : ''}
${first.confusionMatrix ? `- Confusion Matrix: ${JSON.stringify(first.confusionMatrix.matrix)}` : ''}
`;
    }
  }

  if (deployments && deployments.length > 0) {
    prompt += `
DEPLOYMENTS:
${deployments.map((d: any) => `- ${d.modelName} ${d.version}: status=${d.status}, endpoint=${d.endpoint}, predictions=${d.predictionCount}, p50=${d.latencyMsP50?.toFixed(1)}ms`).join('\n')}
`;
  }

  if (driftReports && driftReports.length > 0) {
    const latest = driftReports[driftReports.length - 1];
    prompt += `
DRIFT MONITORING (Latest):
- Overall Drift Score: ${latest.overallDriftScore?.toFixed(2)}
- Drift Detected: ${latest.driftDetected}
- Retraining Recommended: ${latest.retrainingRecommended}
- Recommendation: ${latest.recommendation}
- Top Drifted Features: ${latest.featureDrift?.filter((f: any) => f.driftLevel !== 'none').slice(0, 5).map((f: any) => `${f.feature} (PSI=${f.psi?.toFixed(4)}, ${f.driftLevel})`).join(', ') || 'None'}
`;
  }

  if (insights && insights.length > 0) {
    const pending = insights.filter((i: any) => i.status === 'pending');
    if (pending.length > 0) {
      prompt += `
ACTIVE INSIGHTS (${pending.length} pending):
${pending.slice(0, 8).map((i: any) => `- [${i.severity.toUpperCase()}] ${i.title}: ${i.message}`).join('\n')}
`;
    }
  }

  prompt += `
Answer the user's question using this real project data. Be specific, use actual numbers and column names. If the user asks about something not in the data, explain what they need to do to get that information.`;

  return prompt;
}
