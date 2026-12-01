"""
VLM Description Layer for Crack Defect Analysis
Based on YOLO + VLM collaborative architecture.
Calls Qwen-VL-Max via DashScope API to generate structured defect reports.
"""

import os
import json
import base64
import time
import cv2
import numpy as np
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from pathlib import Path
import requests


@dataclass
class VLMDefectReport:
    """Structured VLM defect analysis report for a single crack region."""
    defect_id: str
    description: str
    morphology: str          # linear, network, branching, isolated, etc.
    crack_type: str          # structural, weathering, unloading, thermal, etc.
    severity: str            # low, medium, high, critical
    possible_causes: List[str]
    technical_basis: str
    handling_suggestion: str
    risk_assessment: str
    confidence: float
    raw_response: str = ""
    error: str = ""


class QwenVLMDescriber:
    """
    Qwen-VL API based visual-language describer for crack defects.
    Uses Alibaba Cloud DashScope API endpoint.
    """

    DASHSCOPE_ENDPOINT = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
    DEFAULT_MODEL = "qwen-vl-max"
    TIMEOUT_SECONDS = 30

    def __init__(self, api_key: Optional[str] = None, model: str = DEFAULT_MODEL):
        """
        Initialize VLM describer.

        Args:
            api_key: DashScope API key. If None, reads from QWEN_API_KEY env var.
            model: Qwen-VL model name.
        """
        self.api_key = api_key or os.environ.get("QWEN_API_KEY", "")
        self.model = model

        if not self.api_key:
            raise ValueError("API key is required. Provide api_key or set QWEN_API_KEY env var.")

    def _encode_image(self, image: np.ndarray) -> str:
        """Encode OpenCV BGR image to base64 JPEG."""
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        _, buffer = cv2.imencode('.jpg', image)
        if buffer is None:
            raise ValueError("Failed to encode image to JPEG")

        return base64.b64encode(buffer).decode('utf-8')

    def _build_crack_prompt(self, context: Dict[str, Any]) -> str:
        """Build a structured prompt for crack defect analysis."""
        detection_info = context.get("detection", {})
        measurement_info = context.get("measurement", {})

        prompt = f"""你是一名岩石力学与工程地质领域的资深专家，擅长通过图像识别和量化分析岩体裂隙缺陷。
请对以下裂隙图像进行专业分析，并严格按照指定 JSON 格式输出。

## 输入信息
1. YOLO 检测结果：置信度 {detection_info.get('confidence', '未知')}%，边界框 {detection_info.get('bbox', '未知')}
2. 高精度几何测量结果：
"""
        if measurement_info:
            prompt += f"""   - 裂隙总段数：{measurement_info.get('num_separated', '未知')}
   - 最长段长度：{measurement_info.get('max_length_mm', '未知')} mm
   - 平均宽度：{measurement_info.get('avg_width_mm', '未知')} mm
   - 倾角范围：{measurement_info.get('angle_range', '未知')}°
"""
        else:
            prompt += "   - 暂无几何测量数据\n"

        prompt += """
## 分析要求
请从以下维度进行专业分析：
1. **缺陷描述**：描述裂隙的形态特征（如线性、网状、分枝状、孤立状）、空间分布和扩展趋势
2. **裂隙类型**：判断是构造裂隙、风化裂隙、卸荷裂隙、温度裂隙还是其他类型
3. **严重程度**：综合长度、宽度、连通性和发育程度，评估为轻微/中等/严重/危急
4. **可能成因**：列出导致该裂隙产生的主要原因（至少2-3项），并说明判断依据
5. **技术分析依据**：基于岩石力学、地质构造、工程环境等理论，解释裂隙形成机理
6. **处理建议**：给出针对该裂隙的监测、加固或治理建议
7. **风险评价**：评估该裂隙对工程安全可能造成的潜在风险

## 输出格式
必须严格按以下 JSON 格式输出，不要添加任何额外说明文字：
{
  "description": "缺陷形态和位置描述",
  "morphology": "线性/网状/分枝状/孤立状/其他",
  "crack_type": "构造裂隙/风化裂隙/卸荷裂隙/温度裂隙/其他",
  "severity": "轻微/中等/严重/危急",
  "possible_causes": ["成因1", "成因2", "成因3"],
  "technical_basis": "裂隙形成的技术分析依据",
  "handling_suggestion": "监测/加固/治理建议",
  "risk_assessment": "潜在风险评估"
}
"""
        return prompt

    def _call_api(self, image_base64: str, prompt: str) -> Dict[str, Any]:
        """Call DashScope Qwen-VL API."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.model,
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"image": f"data:image/jpeg;base64,{image_base64}"},
                            {"text": prompt}
                        ]
                    }
                ]
            }
        }

        response = requests.post(
            self.DASHSCOPE_ENDPOINT,
            headers=headers,
            json=payload,
            timeout=self.TIMEOUT_SECONDS
        )
        response.raise_for_status()
        return response.json()

    def _extract_text(self, api_response: Dict[str, Any]) -> str:
        """Extract text content from DashScope API response."""
        try:
            choices = api_response.get("output", {}).get("choices", [])
            if choices:
                content = choices[0].get("message", {}).get("content", "")
                # Handle new DashScope format where content is a list of dicts
                if isinstance(content, list):
                    text_parts = []
                    for item in content:
                        if isinstance(item, dict) and "text" in item:
                            text_parts.append(item["text"])
                    return "\n".join(text_parts)
                return content
        except Exception:
            pass
        return ""

    def _parse_json_response(self, text: str) -> Dict[str, Any]:
        """Parse JSON from VLM response with fallback."""
        # Try direct JSON parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to find JSON block
        try:
            start = text.find("{")
            end = text.rfind("}") + 1
            if start != -1 and end > start:
                return json.loads(text[start:end])
        except json.JSONDecodeError:
            pass

        # Fallback: return empty structure
        return {}

    def _create_fallback_report(self, defect_id: str, error_msg: str) -> VLMDefectReport:
        """Create fallback report when API fails."""
        return VLMDefectReport(
            defect_id=defect_id,
            description="VLM分析服务暂时不可用，请稍后重试或人工复核。",
            morphology="未知",
            crack_type="未知",
            severity="未知",
            possible_causes=["服务调用异常"],
            technical_basis=f"调用异常：{error_msg}",
            handling_suggestion="建议人工检查并重新调用分析服务",
            risk_assessment="无法评估",
            confidence=0.0,
            error=error_msg,
        )

    def describe_defect(
        self,
        image: np.ndarray,
        defect_id: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> VLMDefectReport:
        """
        Generate a structured defect report for a single crack region.

        Args:
            image: Cropped defect region image (BGR format)
            defect_id: Unique defect identifier
            context: Optional context dict with detection and measurement info

        Returns:
            VLMDefectReport structured report
        """
        context = context or {}

        try:
            image_base64 = self._encode_image(image)
            prompt = self._build_crack_prompt(context)

            start_time = time.time()
            api_response = self._call_api(image_base64, prompt)
            elapsed_ms = (time.time() - start_time) * 1000

            raw_text = self._extract_text(api_response)
            parsed = self._parse_json_response(raw_text)

            return VLMDefectReport(
                defect_id=defect_id,
                description=parsed.get("description", ""),
                morphology=parsed.get("morphology", "未知"),
                crack_type=parsed.get("crack_type", "未知"),
                severity=parsed.get("severity", "未知"),
                possible_causes=parsed.get("possible_causes", []),
                technical_basis=parsed.get("technical_basis", ""),
                handling_suggestion=parsed.get("handling_suggestion", ""),
                risk_assessment=parsed.get("risk_assessment", ""),
                confidence=1.0,  # API success
                raw_response=raw_text,
            )

        except Exception as e:
            error_msg = str(e)
            print(f"VLM API call failed for {defect_id}: {error_msg}")
            return self._create_fallback_report(defect_id, error_msg)

    def batch_describe(
        self,
        image: np.ndarray,
        defects: List[Dict[str, Any]],
    ) -> List[VLMDefectReport]:
        """
        Generate VLM reports for multiple detected defects.

        Args:
            image: Original full image (BGR)
            defects: List of defect dicts with bbox, confidence, measurements

        Returns:
            List of VLMDefectReport
        """
        reports = []

        for idx, defect in enumerate(defects):
            bbox = defect.get("bbox", {})
            x1, y1 = int(bbox.get("x1", 0)), int(bbox.get("y1", 0))
            x2, y2 = int(bbox.get("x2", 0)), int(bbox.get("y2", 0))

            # Add padding for context
            pad = 20
            img_h, img_w = image.shape[:2]
            x1_pad = max(0, x1 - pad)
            y1_pad = max(0, y1 - pad)
            x2_pad = min(img_w, x2 + pad)
            y2_pad = min(img_h, y2 + pad)

            crop = image[y1_pad:y2_pad, x1_pad:x2_pad]

            if crop.size == 0:
                reports.append(self._create_fallback_report(f"DEFECT_{idx+1}", "Empty crop"))
                continue

            context = {
                "detection": {
                    "confidence": round(defect.get("confidence", 0) * 100, 1),
                    "bbox": f"({x1}, {y1}, {x2}, {y2})",
                },
                "measurement": defect.get("measurement_summary", {}),
            }

            report = self.describe_defect(crop, f"DEFECT_{idx+1}", context)
            reports.append(report)

        return reports


if __name__ == "__main__":
    import os

    # Test with environment variable or placeholder
    api_key = os.environ.get("QWEN_API_KEY", "")

    if not api_key:
        print("Please set QWEN_API_KEY environment variable to test")
        exit(0)

    describer = QwenVLMDescriber(api_key=api_key)

    # Create a synthetic test image
    test_img = np.ones((200, 200, 3), dtype=np.uint8) * 200
    cv2.line(test_img, (50, 50), (150, 150), (50, 50, 50), 3)

    context = {
        "detection": {"confidence": 92.5, "bbox": "(50, 50, 150, 150)"},
        "measurement": {
            "num_separated": 1,
            "max_length_mm": 14.1,
            "avg_width_mm": 0.3,
            "angle_range": "45°",
        }
    }

    report = describer.describe_defect(test_img, "TEST_001", context)
    print(json.dumps(report.__dict__, ensure_ascii=False, indent=2))
