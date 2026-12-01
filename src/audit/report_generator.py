"""
Report Generator for Web Application

Provides an in-memory report generation function used by app.py.
Generates a professional Markdown report without reloading the model.
"""

import os
import json
import cv2
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Optional

from src.measurement.crack_measurement import batch_measure, comparison_summary
from src.audit.qwen_auditor import QwenAuditor


def _build_vlm_context(defect: Dict[str, Any]) -> Dict[str, Any]:
    """Build VLM context from detection data."""
    bbox = defect.get("bbox", {})
    return {
        "detection": {
            "confidence": round(defect.get("confidence", 0) * 100, 1),
            "bbox": f"({bbox.get('x1', 0)}, {bbox.get('y1', 0)}, {bbox.get('x2', 0)}, {bbox.get('y2', 0)})",
        },
        "measurement": defect.get("measurement_summary", {}),
    }


def _parse_json_response(raw_text: str) -> Dict[str, Any]:
    """Parse JSON from VLM response text."""
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass

    try:
        start = raw_text.find("{")
        end = raw_text.rfind("}") + 1
        if start != -1 and end > start:
            return json.loads(raw_text[start:end])
    except json.JSONDecodeError:
        pass

    return {}


def _build_measurement_summary_from_detections(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract measurement summaries from detections."""
    summaries = []
    for det in detections:
        sep = det.get("separation", {})
        if not sep:
            continue

        cracks = sep.get("cracks", [])
        if not cracks:
            continue

        lengths = [c.get("length_mm", 0) for c in cracks]
        widths = [c.get("width_mm", 0) for c in cracks]
        angles = [c.get("dip_angle_deg", 0) for c in cracks]

        summaries.append({
            "num_separated": len(cracks),
            "max_length_mm": round(max(lengths), 2),
            "avg_length_mm": round(float(np.mean(lengths)), 2),
            "avg_width_mm": round(float(np.mean(widths)), 2),
            "min_width_mm": round(min(widths), 2),
            "max_width_mm": round(max(widths), 2),
            "angle_range": f"{round(min(angles), 1)}° - {round(max(angles), 1)}°",
        })

    return summaries


def _prepare_vlm_reports(
    image_path: str,
    detections: List[Dict[str, Any]],
    auditor: Optional[QwenAuditor] = None,
    scene: Optional[Dict[str, Any]] = None,
    image: Optional[np.ndarray] = None,
) -> List:
    """Build defect contexts and run the local VLM once; returns VLM report list."""
    return prepare_vlm_reports(image_path, detections, auditor, scene=scene, image=image)[0]


def prepare_vlm_reports(
    image_path: Optional[str],
    detections: List[Dict[str, Any]],
    auditor: Optional[QwenAuditor] = None,
    scene: Optional[Dict[str, Any]] = None,
    image: Optional[np.ndarray] = None,
):
    """
    Run the local VLM over every detected defect (one pass) and collect the
    measurement summaries used by both report variants.

    Args:
        image_path: path of the analysed image; used when ``image`` is None
        detections: detection dicts from the pipeline
        auditor: local VLM auditor (None -> no VLM section)
        scene: scene recognition result, forwarded to the VLM prompt
        image: already-loaded BGR image (avoids re-reading the file from disk)

    Returns:
        (vlm_reports, measurement_summaries)
    """
    all_measurements = _build_measurement_summary_from_detections(detections)

    defects_for_vlm = []
    for i, det in enumerate(detections):
        bbox = {"x1": det["x1"], "y1": det["y1"], "x2": det["x2"], "y2": det["y2"]}
        measurement_summary = {}

        sep = det.get("separation", {})
        if sep:
            cracks = sep.get("cracks", [])
            if cracks:
                lengths = [c.get("length_mm", 0) for c in cracks]
                widths = [c.get("width_mm", 0) for c in cracks]
                angles = [c.get("dip_angle_deg", 0) for c in cracks]
                measurement_summary = {
                    "num_separated": len(cracks),
                    "max_length_mm": round(max(lengths), 2),
                    "avg_length_mm": round(float(np.mean(lengths)), 2),
                    "avg_width_mm": round(float(np.mean(widths)), 2),
                    "angle_range": f"{round(min(angles), 1)}° - {round(max(angles), 1)}°",
                }

        defects_for_vlm.append({
            "id": i,
            "bbox": bbox,
            "confidence": det.get("confidence", 0),
            "measurement_summary": measurement_summary,
            "scene": scene or {},
        })

    if auditor is None:
        return [], all_measurements
    try:
        if image is None:
            image = cv2.imread(str(image_path)) if image_path else None
        if image is None:
            return [], all_measurements
        return auditor.batch_describe(image, defects_for_vlm), all_measurements
    except Exception as e:
        print(f"Local VLM report generation failed: {e}")
        return [], all_measurements


def generate_report_from_detections(
    image_path: str,
    detections: List[Dict[str, Any]],
    auditor: Optional[QwenAuditor] = None,
    scale_mm_per_px: float = 0.1,
    summary: bool = False,
    category: str = "",
    severity_score: float = 0.0,
    classification_reason: str = "",
    scene: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Generate a Markdown report from existing detection results.

    Args:
        image_path: Path to analyzed image
        detections: Detection results from /api/detect
        auditor: QwenAuditor instance for local VLM analysis (if None, skip VLM)
        scale_mm_per_px: Pixel scale factor
        summary: True 生成精简版报告，False 生成完整版报告
        category: 裂隙分类（无裂隙/轻微/中等/严重/危急）
        severity_score: 严重程度评分 0-100
        classification_reason: 分类判定依据
        scene: 场景识别结果（SceneResult.to_dict()），None 表示跳过场景小节

    Returns:
        Markdown report string
    """
    all_measurements = _build_measurement_summary_from_detections(detections)
    vlm_reports = _prepare_vlm_reports(image_path, detections, auditor, scene=scene)
    builder = build_summary_markdown_report if summary else build_markdown_report
    return builder(
        image_path,
        detections,
        vlm_reports,
        all_measurements,
        category=category,
        severity_score=severity_score,
        classification_reason=classification_reason,
        scene=scene,
    )


def generate_reports(
    image_path: str,
    detections: List[Dict[str, Any]],
    auditor: Optional[QwenAuditor] = None,
    scale_mm_per_px: float = 0.1,
    category: str = "",
    severity_score: float = 0.0,
    classification_reason: str = "",
    scene: Optional[Dict[str, Any]] = None,
):
    """
    一次性调用 VLM，生成完整版与精简版两份 Markdown 报告。
    Returns:
        (detailed_md, summary_md)
    """
    all_measurements = _build_measurement_summary_from_detections(detections)
    vlm_reports = _prepare_vlm_reports(image_path, detections, auditor, scene=scene)
    detailed = build_markdown_report(
        image_path, detections, vlm_reports, all_measurements,
        category=category, severity_score=severity_score,
        classification_reason=classification_reason, scene=scene,
    )
    summary = build_summary_markdown_report(
        image_path, detections, vlm_reports, all_measurements,
        category=category, severity_score=severity_score,
        classification_reason=classification_reason, scene=scene,
    )
    return detailed, summary


def _collect_vlm_insights(vlm_reports: List) -> Dict[str, Any]:
    """Extract summary insights from VLM reports."""
    crack_types = {}
    severities = {}
    all_causes = []
    morphologies = {}

    for r in vlm_reports:
        if r and hasattr(r, 'crack_type'):
            t = r.crack_type
            crack_types[t] = crack_types.get(t, 0) + 1
        if r and hasattr(r, 'severity'):
            s = r.severity
            severities[s] = severities.get(s, 0) + 1
        if r and hasattr(r, 'possible_causes') and r.possible_causes:
            all_causes.extend(r.possible_causes)
        if r and hasattr(r, 'morphology'):
            m = r.morphology
            morphologies[m] = morphologies.get(m, 0) + 1

    dominant_type = max(crack_types, key=crack_types.get) if crack_types else None
    dominant_severity = max(severities, key=severities.get) if severities else None
    dominant_morph = max(morphologies, key=morphologies.get) if morphologies else None

    cause_counts = {}
    for c in all_causes:
        cause_counts[c] = cause_counts.get(c, 0) + 1
    top_causes = sorted(cause_counts, key=cause_counts.get, reverse=True)[:5] if cause_counts else []

    return {
        "dominant_type": dominant_type,
        "dominant_severity": dominant_severity,
        "dominant_morphology": dominant_morph,
        "top_causes": top_causes,
        "type_distribution": crack_types,
        "severity_distribution": severities,
        "morphology_distribution": morphologies,
        "vlm_available": len(vlm_reports) > 0,
    }


def _scene_block(scene: Optional[Dict[str, Any]], compact: bool = False) -> List[str]:
    """渲染「检测场景」小节。scene 为空时返回空列表，保证旧调用完全不受影响。"""
    if not scene or not scene.get("label"):
        return []

    label = scene.get("label", "")
    lines: List[str] = []

    if compact:
        seg = f"**检测场景**：**{label}**"
        if scene.get("sub_scene"):
            seg += f"（{scene['sub_scene']}）"
        conf = scene.get("confidence")
        if isinstance(conf, (int, float)):
            seg += f"　场景置信度：**{conf:.2f}**"
        lines.append(seg)
        return lines

    lines.append("### 检测场景")
    lines.append("")
    lines.append("| 项目 | 内容 |")
    lines.append("|------|------|")
    lines.append(f"| 场景类别 | **{label}** |")
    if scene.get("sub_scene"):
        lines.append(f"| 细分构件 | {scene['sub_scene']} |")
    if scene.get("material"):
        lines.append(f"| 表面材质 | {scene['material']} |")
    conf = scene.get("confidence")
    if isinstance(conf, (int, float)):
        lines.append(f"| 场景置信度 | {conf:.2f} |")
    if scene.get("backend"):
        lines.append(f"| 识别方式 | {scene['backend']} |")
    lines.append("")
    if scene.get("evidence"):
        lines.append(f"> 判断依据：{scene['evidence']}")
        lines.append("")
    if not scene.get("reliable", True):
        lines.append("> ⚠ 场景识别置信度偏低，上述场景判断仅供参考，建议人工确认。")
        lines.append("")
    if scene.get("scale_note"):
        lines.append(f"> **尺度标定提示**：{scene['scale_note']}")
        lines.append("")
    return lines


def build_markdown_report(
    image_path: str,
    detections: List[Dict[str, Any]],
    vlm_reports: List,
    all_measurements: List[Dict[str, Any]],
    category: str = "",
    severity_score: float = 0.0,
    classification_reason: str = "",
    scene: Optional[Dict[str, Any]] = None,
) -> str:
    """Build professional Markdown report."""

    total_separated = sum(m.get("num_separated", 0) for m in all_measurements)
    avg_lengths = [m.get("avg_length_mm", 0) for m in all_measurements]
    avg_widths = [m.get("avg_width_mm", 0) for m in all_measurements]
    vlm_insights = _collect_vlm_insights(vlm_reports)

    lines = []
    lines.append("# 岩石裂隙缺陷分析报告")
    lines.append("")
    lines.append(f"**报告生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**分析图像**：{image_path}")
    lines.append(f"**检测模型**：YOLO26s-seg + 混合注意力机制")
    lines.append(f"**语义分析模型**：Qwen3-VL-2B（本地视觉语言大模型）")
    lines.append("")

    # Executive summary
    lines.append("## 一、执行摘要")
    lines.append("")
    lines.append(f"本次分析共检测出 **{len(detections)}** 个裂隙区域，经分离后得到 **{total_separated}** 段独立裂隙。")
    if avg_lengths:
        lines.append(f"裂隙平均长度 **{np.mean(avg_lengths):.2f} mm**，平均宽度 **{np.mean(avg_widths):.2f} mm**。")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("|------|------|")
    lines.append(f"| 检测裂隙区域数 | {len(detections)} |")
    lines.append(f"| 分离后独立裂隙段数 | {total_separated} |")
    lines.append(f"| 平均裂隙长度 | {np.mean(avg_lengths):.2f} mm |" if avg_lengths else "| 平均裂隙长度 | - |")
    lines.append(f"| 平均裂隙宽度 | {np.mean(avg_widths):.2f} mm |" if avg_widths else "| 平均裂隙宽度 | - |")
    lines.append("")
    if category:
        lines.append(f"**综合判定**：裂隙分类 **「{category}」**，严重程度评分 **{severity_score:.1f} / 100**。")
        lines.append("")

    # Scene recognition (only rendered when a scene result is supplied)
    lines.extend(_scene_block(scene))

    # Crack genesis analysis — dynamically built from VLM insights + measurement data
    lines.append("## 二、裂隙特征综合分析")
    lines.append("")

    if not detections:
        lines.append("本次检测未发现明显裂隙区域，图像结构完整，无需进行成因分析。")
        lines.append("")

    elif vlm_insights["vlm_available"]:
        lines.append("基于 Qwen3-VL-2B 多模态分析结果与高精度几何测量数据，以下对各裂隙区域的特征进行综合研判。")
        lines.append("")

        dt = vlm_insights["dominant_type"]
        dm = vlm_insights["dominant_morphology"]
        ds = vlm_insights["dominant_severity"]

        if dt:
            lines.append("### 2.1 主导裂隙类型")
            lines.append("")
            lines.append(f"本次检测图像中各裂隙区域的类型分布如下：")
            lines.append("")
            lines.append("| 裂隙类型 | 出现频次 |")
            lines.append("|----------|----------|")
            for t, cnt in sorted(vlm_insights["type_distribution"].items(), key=lambda x: -x[1]):
                lines.append(f"| {t} | {cnt} 处 |")
            lines.append("")
            type_desc = {
                "构造裂隙": "表明岩体曾受较强构造应力，裂隙受区域地质构造控制，延伸稳定",
                "风化裂隙": "表明岩体表层风化作用显著，裂隙多呈网状、短小密集分布",
                "卸荷裂隙": "表明工程开挖导致应力释放，裂隙多平行于临空面发育",
                "温度裂隙": "表明热应力变化导致表层开裂，多呈龟裂状或平行细密纹理",
            }
            desc = type_desc.get(dt, "综合图像特征与量化数据判定")
            lines.append(f"**研判结论**：{desc}。")
            lines.append("")

        if dm:
            lines.append("### 2.2 裂隙形态特征")
            lines.append("")
            lines.append("| 形态类型 | 出现频次 |")
            lines.append("|----------|----------|")
            for m, cnt in sorted(vlm_insights["morphology_distribution"].items(), key=lambda x: -x[1]):
                lines.append(f"| {m} | {cnt} 处 |")
            lines.append("")
            morph_desc = {
                "线性": "裂隙延伸方向明确，呈直线或微弯延伸，受单一方向应力控制",
                "网状": "裂隙相互交错形成网格状，多反映多期次应力场叠加或风化作用",
                "分枝状": "主干裂隙延伸并产生次级分枝，表明裂隙在扩展过程中应力方向发生偏转",
                "孤立状": "裂隙呈孤立短裂缝发育，多为局部应力集中或材料缺陷所致",
            }
            lines.append(f"**形态分析**：{morph_desc.get(dm, '综合图像特征分析')}。")
            lines.append("")

        if vlm_insights["top_causes"]:
            lines.append("### 2.3 可能成因分析")
            lines.append("")
            lines.append("综合 VLM 对各区域的研判结果，裂隙的主要成因按重要性排序如下：")
            lines.append("")
            for j, cause in enumerate(vlm_insights["top_causes"], 1):
                lines.append(f"{j}. {cause}")
            lines.append("")

        lines.append("### 2.4 几何数据佐证")
        lines.append("")
        min_w = min(avg_widths) if avg_widths else 0
        max_w = max(avg_widths) if avg_widths else 0
        min_l = min(avg_lengths) if avg_lengths else 0
        max_l = max(avg_lengths) if avg_lengths else 0
        lines.append(f"- 宽度范围：**{min_w:.2f} ~ {max_w:.2f} mm**（反映裂隙张开程度）")
        lines.append(f"- 长度范围：**{min_l:.2f} ~ {max_l:.2f} mm**（反映裂隙延伸规模）")
        lines.append(f"- 分离裂隙段数：**{total_separated}** 段（反映裂隙密度与连通性）")
        lines.append("")

        if ds:
            lines.append(f"**综合评估**：Qwen3-VL-2B 判定本图像整体严重程度为 **「{ds}」**。")
            lines.append("")

    else:
        lines.append("Qwen3-VL-2B 模型未生成语义分析结果，以下仅基于几何测量数据对裂隙特征进行概述。")
        lines.append("")
        if avg_widths:
            lines.append(f"裂隙平均宽度 **{np.mean(avg_widths):.2f} mm**，最大宽度 **{max(avg_widths):.2f} mm**。")
        if avg_lengths:
            lines.append(f"裂隙平均长度 **{np.mean(avg_lengths):.2f} mm**，最大长度 **{max(avg_lengths):.2f} mm**。")
        lines.append(f"共分离出 **{total_separated}** 段独立裂隙。")
        lines.append("")

    # Detailed defect analysis
    lines.append("## 三、检测区域详细分析")
    lines.append("")

    if not detections:
        lines.append("未检测到明显裂隙区域。")
    else:
        for i in range(len(detections)):
            idx = i + 1
            defect = detections[i]
            report = vlm_reports[i] if i < len(vlm_reports) else {}
            bbox = {
                "x1": defect.get("x1", 0),
                "y1": defect.get("y1", 0),
                "x2": defect.get("x2", 0),
                "y2": defect.get("y2", 0),
            }
            conf = defect.get("confidence", 0)
            measurement = all_measurements[i] if i < len(all_measurements) else {}

            lines.append(f"### 3.{idx} 裂隙区域 #{idx}")
            lines.append("")
            lines.append("**检测信息**")
            lines.append("")
            lines.append("| 项目 | 数值 |")
            lines.append("|------|------|")
            lines.append(f"| 边界框 | ({bbox['x1']:.1f}, {bbox['y1']:.1f}) - ({bbox['x2']:.1f}, {bbox['y2']:.1f}) |")
            lines.append(f"| 置信度 | {conf*100:.1f}% |")
            lines.append(f"| 分离段数 | {measurement.get('num_separated', 'N/A')} |")
            lines.append(f"| 最长段长度 | {measurement.get('max_length_mm', 'N/A')} mm |")
            lines.append(f"| 平均宽度 | {measurement.get('avg_width_mm', 'N/A')} mm |")
            lines.append(f"| 倾角范围 | {measurement.get('angle_range', 'N/A')} |")
            lines.append("")

            lines.append("**高精度几何测量结果**")
            lines.append("")
            sep = defect.get("separation", {})
            cracks = sep.get("cracks", [])
            if cracks:
                lines.append("| 段ID | 长度(mm) | 宽度(mm) | 倾角(°) | 推荐方法 |")
                lines.append("|------|----------|----------|---------|----------|")
                for c in cracks:
                    method_text = _method_text(c.get("recommended_method", ""))
                    lines.append(
                        f"| {c.get('id', 0)} | {c.get('length_mm', 0):.2f} | "
                        f"{c.get('width_mm', 0):.2f} | {c.get('dip_angle_deg', 0):.1f} | {method_text} |"
                    )
            lines.append("")

            if report and hasattr(report, 'description'):
                lines.append("**VLM 语义分析结果**")
                lines.append("")
                lines.append(f"- **缺陷描述**：{report.description}")
                lines.append(f"- **裂隙形态**：{report.morphology}")
                lines.append(f"- **裂隙类型**：{report.crack_type}")
                lines.append(f"- **严重程度**：{report.severity}")
                causes = report.possible_causes if report.possible_causes else ["未提供"]
                lines.append(f"- **可能成因**：{', '.join(causes)}")
                lines.append(f"- **技术分析依据**：{report.technical_basis}")
                lines.append(f"- **处理建议**：{report.handling_suggestion}")
                lines.append(f"- **风险评估**：{report.risk_assessment}")
                lines.append("")

                if report.error:
                    lines.append(f"> ⚠️ VLM 调用异常：{report.error}")
                    lines.append("")

    # Conclusion — data-driven
    lines.append("## 四、结论与建议")
    lines.append("")

    if not detections:
        lines.append("本次检测未发现明显裂隙区域。图像所分析的区域结构完整性较好，无需采取工程治理措施。")
        lines.append("")
        lines.append("建议在后续监测中继续保持关注，如发现新的裂隙发育迹象，及时进行复测。")
        lines.append("")
    else:
        ds = vlm_insights.get("dominant_severity")
        dt = vlm_insights.get("dominant_type")

        if category:
            lines.append(f"**综合判定**：裂隙分类 **「{category}」**，严重程度评分 **{severity_score:.1f} / 100**。")
            lines.append("")
        if classification_reason:
            lines.append(f"**判定依据**：{classification_reason}。")
            lines.append("")

        lines.append("基于 YOLO 检测结果、高精度几何测量数据和 Qwen3-VL-2B 语义分析，提出以下建议：")
        lines.append("")

        sev = category or ds
        for j, s in enumerate(_build_suggestions(sev, dt), 1):
            lines.append(f"{j}. {s}")

        if total_separated > 0:
            lines.append("")
            lines.append(f"**数据支撑**：本次检测共发现 **{len(detections)}** 处裂隙区域、**{total_separated}** 段独立裂隙，")
            lines.append(f"平均宽度 **{np.mean(avg_widths):.2f} mm**，最大宽度 **{max(avg_widths):.2f} mm**。")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append("*本报告由自动化裂隙检测系统生成，仅供工程技术人员参考。关键决策请结合现场勘查和专业判断。*")

    return "\n".join(lines)


def _method_text(method: str) -> str:
    """Map recommendation method to Chinese text."""
    mapping = {
        "use_advanced_higher_precision": "高精度方法",
        "use_advanced_with_fallback_to_traditional": "高精度方法",
        "keep_traditional_due_to_efficiency": "传统方法",
    }
    return mapping.get(method, method)


def _build_suggestions(severity: str, dominant_type: Optional[str]) -> List[str]:
    """按严重程度生成处置建议列表（完整版与精简版共用）。"""
    if severity == "危急":
        return [
            "**紧急处置**：裂隙发育程度已达危急级别，应立即组织专业技术人员现场勘查，制定抢险加固方案。",
            "**安全警戒**：对影响区域设立警戒标识，必要时疏散人员设备，防止突发性岩体失稳。",
            "**应急加固**：优先采用注浆加固、预应力锚索等措施，控制裂隙进一步扩展。",
            "**持续监测**：布设自动化变形监测点，实现24小时实时监测预警。",
        ]
    if severity == "严重":
        lines = [
            "**重点监测**：对宽度大、延伸长的裂隙段布设监测点，每周至少观测一次，关注裂隙扩展速率。",
            "**成因排查**：结合现场地质条件和施工记录，判断主导成因是构造应力、风化还是工程卸荷。",
        ]
        lines.append(
            f"**针对性治理**：根据裂隙主要类型（{dominant_type or '构造应力'}），制定相应的加固方案，如注浆、锚杆、挂网喷射混凝土等。"
        )
        lines.append("**定期复测**：建议每月进行一次复测，评估加固效果，跟踪裂隙动态变化。")
        return lines
    if severity == "中等":
        return [
            "**常规监测**：建议按季度进行复测，重点关注裂隙宽度和长度的变化趋势。",
            "**局部防护**：对表面裂隙采取封闭处理，防止地表水渗入加速裂隙扩展。",
            "**成因分析**：结合工程地质条件，判断裂隙是否与施工扰动或地质构造相关。",
            "**定期巡检**：将裂隙区域纳入日常巡检范围，发现异常及时上报。",
        ]
    return [
        "**常规监测**：对已检测到的裂隙段进行季度性复测，跟踪其扩展趋势。",
        "**表面防护**：对浅表裂隙进行封闭处理，防止水分渗入和风化加剧。",
        "**定期巡检**：将裂隙区域纳入日常巡检范围。",
    ]


def build_summary_markdown_report(
    image_path: str,
    detections: List[Dict[str, Any]],
    vlm_reports: List,
    all_measurements: List[Dict[str, Any]],
    category: str = "",
    severity_score: float = 0.0,
    classification_reason: str = "",
    scene: Optional[Dict[str, Any]] = None,
) -> str:
    """Build a concise summary version of the report."""
    total_separated = sum(m.get("num_separated", 0) for m in all_measurements)
    avg_lengths = [m.get("avg_length_mm", 0) for m in all_measurements]
    avg_widths = [m.get("avg_width_mm", 0) for m in all_measurements]
    vlm_insights = _collect_vlm_insights(vlm_reports)
    dt = vlm_insights.get("dominant_type")

    lines = []
    lines.append("# 岩石裂隙缺陷分析报告 · 精简版")
    lines.append("")
    lines.append(f"**报告生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**分析图像**：{os.path.basename(image_path)}")
    lines.append("")

    lines.append("## 一、检测结论")
    lines.append("")
    if not detections:
        lines.append("**裂隙分类**：**「无裂隙」**")
        lines.append("")
        lines.append("本次检测未发现明显裂隙区域，图像结构完整，无需采取工程治理措施，建议后续保持关注并定期复测。")
        lines.append("")
        lines.extend(_scene_block(scene, compact=True))
        if scene and scene.get("label"):
            lines.append("")
    else:
        cat = category or vlm_insights.get("dominant_severity") or "轻微"
        lines.append(f"**裂隙分类**：**「{cat}」**　**严重程度评分**：**{severity_score:.1f} / 100**")
        lines.append("")
        lines.append("| 指标 | 数值 |")
        lines.append("|------|------|")
        lines.append(f"| 检测裂隙区域 | {len(detections)} 处 |")
        lines.append(f"| 分离裂隙段数 | {total_separated} 段 |")
        lines.append(f"| 平均长度 | {np.mean(avg_lengths):.2f} mm |" if avg_lengths else "| 平均长度 | - |")
        lines.append(f"| 平均宽度 | {np.mean(avg_widths):.2f} mm |" if avg_widths else "| 平均宽度 | - |")
        lines.append(f"| 最大宽度 | {max(avg_widths):.2f} mm |" if avg_widths else "| 最大宽度 | - |")
        lines.append("")
        lines.extend(_scene_block(scene, compact=True))
        if scene and scene.get("label"):
            lines.append("")
        if classification_reason:
            lines.append(f"**判定依据**：{classification_reason}")
            lines.append("")
        if dt:
            lines.append(f"**主导裂隙类型**：{dt}。")
            lines.append("")

    lines.append("## 二、处置建议")
    lines.append("")
    sev = category or vlm_insights.get("dominant_severity")
    for j, s in enumerate(_build_suggestions(sev, dt), 1):
        lines.append(f"{j}. {s}")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("*本报告由自动化裂隙检测系统自动生成，详细分析请查看完整版报告。*")

    return "\n".join(lines)
