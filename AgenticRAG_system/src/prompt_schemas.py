"""Stage definitions and output contracts for post-examination debriefing."""

DEBRIEFING_QUESTION_GENERATION = "debriefing_question_generation"
POST_INTERACTION_EXPLANATION = "post_interaction_explanation"

DEBRIEF_STAGES = {
    DEBRIEFING_QUESTION_GENERATION,
    POST_INTERACTION_EXPLANATION,
}

STAGE_OUTPUT_SCHEMAS = {
    DEBRIEFING_QUESTION_GENERATION: """复盘问题：
1. 概念识别：[识别关键临床线索或相关概念；对应NCJMM Recognize Cues及部分Analyze Cues]
2. 推理校准：[重新审视误解、不安全假设或优先级错误；对应NCJMM Analyze Cues、Prioritize Hypotheses及Generate Solutions]
3. 临床迁移：[将修正后的推理用于相似情境并反思行动或监测重点；对应NCJMM Take Actions及Evaluate Outcomes]""",
    POST_INTERACTION_EXPLANATION: """复盘问题：
1. 概念识别：[识别关键临床线索或相关概念；对应NCJMM Recognize Cues及部分Analyze Cues]
2. 推理校准：[重新审视误解、不安全假设或优先级错误；对应NCJMM Analyze Cues、Prioritize Hypotheses及Generate Solutions]
3. 临床迁移：[将修正后的推理用于相似情境并反思行动或监测重点；对应NCJMM Take Actions及Evaluate Outcomes]
复盘问题解释：
1. 概念识别：[与问题1对应的简明、循证概念解释]
2. 推理校准：[与问题2对应的临床推理及可能知识差距解释]
3. 临床迁移：[与问题3对应的行动、监测和结果评价解释]
学习建议：
[针对已识别知识差距的具体、可执行建议]
依据来源：
[仅列出运行时提供的可核验来源标识；无可核验来源时写“Not available in the provided document.”]""",
}


def get_stage_output_schema(stage: str) -> str:
    try:
        return STAGE_OUTPUT_SCHEMAS[stage]
    except KeyError as exc:
        allowed = ", ".join(sorted(DEBRIEF_STAGES))
        raise ValueError(f"Unsupported debriefing stage: {stage}. Expected one of: {allowed}") from exc
