"""
Qwen-VL Audit Module for Crack Detection
Provides semantic analysis and quality control for crack detection results
"""

import os
import json
import yaml
import torch
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Any
from PIL import Image
from dataclasses import dataclass
import time
from threading import RLock

from src.audit.vlm_describer import VLMDefectReport


class JsonClosingCriteria:
    """
    Stop generation as soon as the first complete top-level JSON object closed.

    The prompts ask for a small JSON document, but the model happily keeps
    talking afterwards. Decoding on a 2B model costs ~28 ms per token, so
    stopping at the closing brace saves seconds per defect without changing the
    answer. Works with ``transformers.StoppingCriteriaList`` (duck-typed: only
    needs to be callable).
    """

    def __init__(self, tokenizer, prompt_tokens: int):
        self.tokenizer = tokenizer
        self.prompt_tokens = prompt_tokens
        # Token ids that can carry a closing brace. Checking the newest id is
        # O(1) per step; the full decode only runs when one of them shows up, so
        # the criteria costs microseconds per token instead of a decode.
        self.close_ids = set()
        for probe in ("}", "} ", "\n}"):
            try:
                self.close_ids.update(self.tokenizer.encode(probe, add_special_tokens=False))
            except Exception:  # pragma: no cover - tokenizer should always encode "}"
                pass

    def __call__(self, input_ids, scores=None, **kwargs) -> bool:
        if int(input_ids[0, -1]) not in self.close_ids:
            return False

        text = self.tokenizer.decode(input_ids[0, self.prompt_tokens:], skip_special_tokens=True)
        depth = 0
        started = False
        for ch in text:
            if ch == "{":
                depth += 1
                started = True
            elif ch == "}":
                depth -= 1
        return started and depth <= 0


def strip_code_fence(text: str) -> str:
    """Drop a leading ```json / trailing ``` wrapper if the model added one."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        first_newline = cleaned.find("\n")
        if first_newline != -1:
            cleaned = cleaned[first_newline + 1:]
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
    return cleaned.strip()


@dataclass
class AuditResult:
    """Structured audit result"""
    is_valid_crack: bool
    crack_type: str  # structural, surface, network, other
    severity: str  # light, moderate, severe
    needs_immediate_repair: bool
    confidence: float
    recommended_action: str
    notes: str = ""


class QwenAuditor:
    """
    Qwen-VL based auditor for crack detection results.
    Provides semantic understanding, false positive filtering,
    severity assessment, and detailed defect description.
    """

    def __init__(
        self,
        model_path: str = "Qwen/Qwen3-VL-2B-Instruct",
        config_path: Optional[str] = None,
        device: str = "auto"
    ):
        """
        Initialize Qwen-VL auditor

        Args:
            model_path: HuggingFace model path or local path
            config_path: Path to audit prompts config
            device: Device to use ('cuda', 'cpu', or 'auto')
        """
        self.device = self._setup_device(device)
        self.model = None
        self.processor = None
        self.model_path = model_path
        # Report verbosity. "short" asks the model for terse fields (a defect
        # answer costs ~4 s instead of ~17 s); "full" keeps the original
        # free-form detail. Override with CRACKSIGHT_VLM_DETAIL=full|short.
        self.detail = os.environ.get("CRACKSIGHT_VLM_DETAIL", "short").strip().lower()
        if self.detail not in ("short", "full"):
            self.detail = "short"
        self.token_budget = {"short": 256, "full": 512}[self.detail]

        # Load audit prompts
        if config_path is None:
            config_path = Path(__file__).parent.parent.parent / "configs" / "audit_prompts.yaml"

        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.system_prompt = self.config.get("system_prompt", "")
        self.prompts = self.config.get("prompts", {})
        self._load_success = False
        self._generate_lock = RLock()

    def _setup_device(self, device: str) -> str:
        """Setup computation device"""
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif torch.backends.mps.is_available():
                return "mps"
            else:
                return "cpu"
        return device

    def load_model(self):
        """Load Qwen-VL model and processor"""
        if self.model is not None:
            return

        print(f"Loading Qwen-VL model: {self.model_path}")
        print(f"Device: {self.device}")

        try:
            from transformers import AutoModelForVision2Seq, AutoProcessor

            # Determine local model path
            local_path = self.model_path
            if not os.path.isdir(self.model_path):
                try:
                    from modelscope.hub.snapshot_download import snapshot_download
                    print("Downloading model from ModelScope...")
                    local_path = snapshot_download(self.model_path)
                    print(f"Model downloaded to: {local_path}")
                except Exception as e:
                    print(f"ModelScope download failed (will try HuggingFace cache): {e}")

            # bfloat16 keeps the numerics of the decoder stable on Blackwell
            # while measuring the same decode speed as float16; `sdpa` selects
            # the fused attention kernel when available. Weights are moved with
            # .to() rather than device_map so no accelerate dispatch hooks sit on
            # the per-token path.
            dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            load_kwargs = {"dtype": dtype, "low_cpu_mem_usage": True}
            if self.device == "cuda":
                load_kwargs["attn_implementation"] = "sdpa"
            try:
                self.model = AutoModelForVision2Seq.from_pretrained(local_path, **load_kwargs)
            except (TypeError, ValueError) as exc:
                # Older transformers builds do not accept `dtype`, and some
                # setups lack an sdpa kernel for this architecture.
                print(f"Falling back to default load options ({exc})")
                self.model = AutoModelForVision2Seq.from_pretrained(
                    local_path,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                )
            self.model.to(self.device)
            self.model.eval()

            # Load processor
            self.processor = AutoProcessor.from_pretrained(local_path)

            self._load_success = True
            print("Model loaded successfully!")

        except ImportError:
            print("ERROR: transformers library not installed")
            print("Install with: pip install transformers qwen-vl-utils")
            raise

    def _prepare_cropped_image(self, image: np.ndarray, bbox: Dict) -> Image.Image:
        """
        Prepare cropped image with extended context

        Args:
            image: Original image (BGR)
            bbox: Bounding box dict with x1, y1, x2, y2

        Returns:
            PIL Image
        """
        # Extract bbox
        x1 = int(bbox["x1"])
        y1 = int(bbox["y1"])
        x2 = int(bbox["x2"])
        y2 = int(bbox["y2"])

        # Calculate extension for context (15-20%)
        w = x2 - x1
        h = y2 - y1
        pad_w = int(w * 0.15)
        pad_h = int(h * 0.15)

        # Apply padding with bounds checking
        img_h, img_w = image.shape[:2]
        x1_pad = max(0, x1 - pad_w)
        y1_pad = max(0, y1 - pad_h)
        x2_pad = min(img_w, x2 + pad_w)
        y2_pad = min(img_h, y2 + pad_h)

        # Crop
        cropped = image[y1_pad:y2_pad, x1_pad:x2_pad]

        # Convert BGR to RGB
        cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)

        return Image.fromarray(cropped_rgb)

    def _create_messages(self, prompt_name: str, image: Image.Image) -> List[Dict]:
        """Create messages for Qwen-VL"""
        prompt_config = self.prompts.get(prompt_name, {})
        template = prompt_config.get("template", "")

        messages = [
            {
                "role": "system",
                "content": self.system_prompt
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": image,
                    },
                    {
                        "type": "text",
                        "text": template
                    }
                ]
            }
        ]

        return messages

    def _parse_json_response(self, text: str) -> Dict:
        """Parse JSON from model response"""
        # Try to find JSON in the response
        try:
            # Find JSON block
            start = text.find("{")
            end = text.rfind("}") + 1

            if start != -1 and end != 0:
                json_str = text[start:end]
                return json.loads(json_str)
        except json.JSONDecodeError:
            pass

        # Return default structure if parsing fails
        return {
            "is_valid_crack": True,
            "crack_type": "unknown",
            "severity": "unknown",
            "confidence": 0.0,
            "recommended_action": "manual_review",
            "notes": f"Unparseable response: {text[:100]}"
        }

    def generate_text(
        self,
        pil_image: Image.Image,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_p: float = 0.9,
    ) -> str:
        """
        通用单图推理入口：给一张 PIL 图片 + 一段提示词，返回模型原始文本。

        场景识别等「不属于缺陷描述」的任务走这里，避免为了复用而改动
        已经稳定的 describe_defect 链路（那条链路的输入是 bbox 裁剪图）。

        Args:
            pil_image: 待分析图片。场景识别请传整图，不要传裁剪图。
            prompt: 用户侧提示词
            system_prompt: 系统提示词，缺省给一个通用工程助手人设
            max_new_tokens: 生成长度上限
            temperature: 0 表示贪婪解码
            top_p: 采样阈值

        Returns:
            模型原始输出文本
        """
        if self.model is None:
            self.load_model()
        if not self._load_success:
            raise RuntimeError("Qwen-VL 模型未就绪，无法执行推理")

        text = self._generate(
            [pil_image],
            [prompt],
            system_prompt=system_prompt or "你是一名严谨的工程图像分析助手。",
            max_new_tokens=max_new_tokens,
            greedy=temperature <= 0,
            temperature=temperature,
            top_p=top_p,
            stop_on_json=True,
        )[0]
        return text

    def _generate(
        self,
        pil_images: List[Image.Image],
        prompts: List[str],
        system_prompt: str,
        max_new_tokens: int,
        greedy: bool = True,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop_on_json: bool = True,
    ) -> List[str]:
        with self._generate_lock:
            return self._generate_unlocked(
                pil_images, prompts, system_prompt, max_new_tokens,
                greedy=greedy, temperature=temperature, top_p=top_p,
                stop_on_json=stop_on_json,
            )

    def _generate_unlocked(
        self,
        pil_images: List[Image.Image],
        prompts: List[str],
        system_prompt: str,
        max_new_tokens: int,
        greedy: bool = True,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stop_on_json: bool = True,
    ) -> List[str]:
        """
        One decode pass over one or more (image, prompt) pairs.

        Batching several defect crops into a single ``generate`` call makes the
        256-token decode budget mostly free for the extra defects instead of
        costing a full generation each.
        """
        if self.model is None:
            self.load_model()
        if not self._load_success:
            raise RuntimeError("Qwen-VL 模型未就绪，无法执行推理")

        texts = []
        for prompt, image in zip(prompts, pil_images):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ]},
            ]
            texts.append(self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

        batched = len(texts) > 1
        padding_side = None
        if batched:
            # Decoder-only batched generation needs left padding; the Qwen
            # processor defaults to right padding, which silently yields garbage.
            tokenizer = self.processor.tokenizer
            padding_side = tokenizer.padding_side
            tokenizer.padding_side = "left"
        try:
            inputs = self.processor(
                text=texts, images=list(pil_images), padding=batched, return_tensors="pt"
            ).to(self.device)
        finally:
            if batched and padding_side is not None:
                self.processor.tokenizer.padding_side = padding_side

        prompt_tokens = int(inputs["input_ids"].shape[-1])
        gen_kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": not greedy}
        if not greedy:
            gen_kwargs.update(temperature=temperature, top_p=top_p)
        if stop_on_json and not batched:
            try:
                from transformers import StoppingCriteriaList

                gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                    [JsonClosingCriteria(self.processor.tokenizer, prompt_tokens)]
                )
            except Exception:  # pragma: no cover - transformers always has it
                pass

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        generated = output_ids[:, prompt_tokens:]
        decoded = self.processor.tokenizer.batch_decode(
            generated, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        return [strip_code_fence(text) for text in decoded]

    def audit_detection(
        self,
        image: np.ndarray,
        bbox: Dict,
        crack_image: Image.Image,
        prompt_name: str = "comprehensive_audit"
    ) -> AuditResult:
        """
        Audit a single crack detection result

        Args:
            image: Original image (BGR)
            bbox: Detection bounding box
            crack_image: PIL Image of cropped crack region
            prompt_name: Which audit prompt to use

        Returns:
            AuditResult with assessment
        """
        if self.model is None:
            self.load_model()

        start_time = time.time()

        # Prepare messages
        messages = self._create_messages(prompt_name, crack_image)

        # Process input
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text],
            images=[crack_image],
            return_tensors="pt"
        ).to(self.device)

        # Generate response
        with self._generate_lock, torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )

        # Decode response
        generated_ids = [
            output_ids[len(input_ids):]
            for input_ids, output_ids in zip(inputs.input_ids, output_ids)
        ]
        response_text = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )[0]

        inference_time = time.time() - start_time

        # Parse response
        result_dict = self._parse_json_response(response_text)

        # Convert to AuditResult
        return AuditResult(
            is_valid_crack=result_dict.get("is_valid_crack", True),
            crack_type=result_dict.get("crack_type", "unknown"),
            severity=result_dict.get("severity", "unknown"),
            needs_immediate_repair=result_dict.get("needs_immediate_repair", False),
            confidence=result_dict.get("confidence", 0.0),
            recommended_action=result_dict.get("recommended_action", "manual_review"),
            notes=f"[{inference_time:.2f}s] {result_dict.get('notes', '')}"
        )

    def filter_false_positives(
        self,
        image: np.ndarray,
        detections: List[Dict],
        crack_images: List[Image.Image]
    ) -> List[Dict]:
        """
        Filter false positives from detection results

        Args:
            image: Original image (BGR)
            detections: List of detection dicts with bbox info
            crack_images: List of cropped crack images

        Returns:
            Filtered detections with audit results
        """
        if self.model is None:
            self.load_model()

        filtered_results = []

        for i, (detection, crack_img) in enumerate(zip(detections, crack_images)):
            print(f"Auditing detection {i+1}/{len(detections)}...")

            audit_result = self.audit_detection(
                image,
                detection,
                crack_img,
                prompt_name="authenticity_check"
            )

            detection["audit"] = {
                "is_valid": audit_result.is_valid_crack,
                "confidence": audit_result.confidence,
                "false_positive_type": audit_result.notes,
            }

            # Only keep valid cracks
            if audit_result.is_valid_crack:
                filtered_results.append(detection)

        print(f"Filtered {len(detections) - len(filtered_results)} false positives")
        return filtered_results

    def describe_defect(
        self,
        image: np.ndarray,
        defect_id: str,
        context: Optional[Dict[str, Any]] = None,
        max_new_tokens: Optional[int] = None,
        greedy: bool = True,
        retry_on_parse_failure: bool = True,
    ) -> VLMDefectReport:
        """
        Generate a structured defect report for a single crack region using local model.

        Args:
            image: Original full image (BGR format)
            defect_id: Unique defect identifier
            context: Optional context dict with bbox, confidence, measurement_summary
            max_new_tokens: decode budget; defaults to the verbosity profile
                (256 tokens for "short", 512 for "full"). Decoding on this GPU
                runs at ~35 tok/s, so the old fixed 512 tokens cost ~14 s per
                defect; generation also stops early once the JSON object closes.
            greedy: greedy decoding (deterministic, no sampling overhead).
            retry_on_parse_failure: if the budget was exhausted before a parseable
                JSON appeared, retry once with twice the budget.

        Returns:
            VLMDefectReport structured report
        """
        if self.model is None:
            try:
                self.load_model()
            except Exception as e:
                return VLMDefectReport(
                    defect_id=defect_id, description="模型加载失败", morphology="未知",
                    crack_type="未知", severity="未知", possible_causes=["模型加载异常"],
                    technical_basis=f"加载异常：{str(e)}",
                    handling_suggestion="请检查显存和模型下载状态",
                    risk_assessment="无法评估", confidence=0.0, error=str(e)
                )

        if not self._load_success:
            return VLMDefectReport(
                defect_id=defect_id, description="模型未就绪", morphology="未知",
                crack_type="未知", severity="未知", possible_causes=["模型未成功加载"],
                technical_basis="模型加载失败，无法执行VLM分析",
                handling_suggestion="请检查日志并重启服务",
                risk_assessment="无法评估", confidence=0.0, error="model not loaded"
            )

        budget = max_new_tokens or self.token_budget
        pil_image, prompt, error = self._build_defect_prompt(image, context or {})
        if error == "empty_crop":
            return VLMDefectReport(
                defect_id=defect_id, description="裁剪区域为空", morphology="未知",
                crack_type="未知", severity="未知", possible_causes=["图像裁剪异常"],
                technical_basis="裁剪区域为空，无法分析",
                handling_suggestion="请检查边界框坐标",
                risk_assessment="无法评估", confidence=0.0, error="Empty crop"
            )
        if error:
            return VLMDefectReport(
                defect_id=defect_id, description="模型未就绪", morphology="未知",
                crack_type="未知", severity="未知", possible_causes=["模型未成功加载"],
                technical_basis="模型加载失败，无法执行VLM分析",
                handling_suggestion="请检查日志并重启服务",
                risk_assessment="无法评估", confidence=0.0, error=error
            )

        prompt = prompt or ""

        system = "你是一名岩石力学与工程地质领域的资深专家。"

        try:
            text = self._generate(
                [pil_image], [prompt], system_prompt=system,
                max_new_tokens=budget, greedy=greedy, stop_on_json=True,
            )[0]
            parsed = self._parse_json_response(text)

            # Budget exhausted before valid JSON -> one retry with a bigger budget.
            if retry_on_parse_failure and not str(parsed.get("description", "")).strip():
                print(f"VLM response for {defect_id} was not parseable; retrying with "
                      f"{budget * 2} tokens")
                text = self._generate(
                    [pil_image], [prompt], system_prompt=system,
                    max_new_tokens=budget * 2, greedy=greedy, stop_on_json=True,
                )[0]
                parsed = self._parse_json_response(text)

            response_text = text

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
                confidence=1.0,
                raw_response=response_text,
            )

        except Exception as e:
            error_msg = str(e)
            print(f"Local VLM inference failed for {defect_id}: {error_msg}")
            return VLMDefectReport(
                defect_id=defect_id, description="本地VLM分析失败", morphology="未知",
                crack_type="未知", severity="未知", possible_causes=["推理异常"],
                technical_basis=f"推理异常：{error_msg}",
                handling_suggestion="请检查模型状态",
                risk_assessment="无法评估", confidence=0.0, error=error_msg
            )

    def _build_defect_prompt(self, image: np.ndarray, context: Dict[str, Any]):
        """
        Crop the defect region and build the analysis prompt.

        Returns ``(pil_image, prompt, error)``; ``error`` is None on success,
        "empty_crop" when the bounding box is degenerate. Shared by the single
        and batched description paths so both ask exactly the same question.
        """
        bbox = context.get("bbox", {})
        conf_val = context.get("confidence", 0)
        measurement = context.get("measurement_summary", {})
        scene = context.get("scene", {}) or {}

        x1 = int(bbox.get("x1", 0))
        y1 = int(bbox.get("y1", 0))
        x2 = int(bbox.get("x2", 0))
        y2 = int(bbox.get("y2", 0))

        pad = 20
        img_h, img_w = image.shape[:2]
        x1_pad = max(0, x1 - pad)
        y1_pad = max(0, y1 - pad)
        x2_pad = min(img_w, x2 + pad)
        y2_pad = min(img_h, y2 + pad)

        crop = image[y1_pad:y2_pad, x1_pad:x2_pad]
        if crop.size == 0:
            return None, None, "empty_crop"

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(crop_rgb)

        # Build detailed engineering analysis prompt
        lines = ["你是一名岩石力学与工程地质领域的资深专家，擅长通过图像识别和量化分析岩体裂隙缺陷。"]
        lines.append("请对以下裂隙图像进行专业分析，并严格按照指定 JSON 格式输出。")
        lines.append("")
        lines.append("## 输入信息")
        lines.append(f"1. YOLO 检测结果：置信度 {conf_val}%，边界框 ({x1}, {y1}, {x2}, {y2})")
        lines.append("2. 高精度几何测量结果：")
        if measurement:
            lines.append(f"   - 裂隙总段数：{measurement.get('num_separated', '未知')}")
            lines.append(f"   - 最长段长度：{measurement.get('max_length_mm', '未知')} mm")
            lines.append(f"   - 平均宽度：{measurement.get('avg_width_mm', '未知')} mm")
            lines.append(f"   - 倾角范围：{measurement.get('angle_range', '未知')}°")
        else:
            lines.append("   - 暂无几何测量数据")
        if scene.get("label"):
            seg = f"3. 检测场景：{scene['label']}"
            if scene.get("sub_scene"):
                seg += f"（{scene['sub_scene']}）"
            if scene.get("material"):
                seg += f"，表面材质：{scene['material']}"
            lines.append(seg)
            lines.append("   注意：该区域是从上述整体场景中裁剪出的局部特写，请结合场景的工程特点研判。")
        lines.append("")
        lines.append("## 分析要求")
        lines.append("请从以下维度进行专业分析：")
        lines.append("1. **缺陷描述**：描述裂隙的形态特征（如线性、网状、分枝状、孤立状）、空间分布和扩展趋势")
        lines.append("2. **裂隙类型**：判断是构造裂隙、风化裂隙、卸荷裂隙、温度裂隙还是其他类型")
        lines.append("3. **严重程度**：综合长度、宽度、连通性和发育程度，评估为轻微/中等/严重/危急")
        lines.append("4. **可能成因**：列出导致该裂隙产生的主要原因（至少2-3项），并说明判断依据")
        lines.append("5. **技术分析依据**：基于岩石力学、地质构造、工程环境等理论，解释裂隙形成机理")
        lines.append("6. **处理建议**：给出针对该裂隙的监测、加固或治理建议")
        lines.append("7. **风险评价**：评估该裂隙对工程安全可能造成的潜在风险")
        lines.append("")
        lines.append("## 输出格式")
        lines.append("必须严格按以下 JSON 格式输出，不要添加任何额外说明文字，也不要使用 Markdown 代码块：")
        brief = self.detail == "short"
        size_hint = "（不超过40字）" if brief else ""
        lines.append('{')
        lines.append(f'  "description": "缺陷形态和位置描述{size_hint}",')
        lines.append('  "morphology": "线性/网状/分枝状/孤立状/其他",')
        lines.append('  "crack_type": "构造裂隙/风化裂隙/卸荷裂隙/温度裂隙/其他",')
        lines.append('  "severity": "轻微/中等/严重/危急",')
        lines.append('  "possible_causes": ["成因1", "成因2", "成因3"],')
        lines.append(f'  "technical_basis": "技术分析依据{"（不超过60字）" if brief else ""}",')
        lines.append(f'  "handling_suggestion": "监测/加固/治理建议{"（不超过60字）" if brief else ""}",')
        lines.append(f'  "risk_assessment": "潜在风险评估{"（不超过40字）" if brief else ""}"')
        lines.append('}')
        if brief:
            lines.append("")
            lines.append("## 篇幅要求（必须遵守）")
            lines.append("- 每个字段只写要点，不要展开论述；")
            lines.append("- possible_causes 最多 3 条，每条不超过 15 字；")
            lines.append("- 直接输出 JSON 本体，第一字符就是 \"{\"，不要前言、结语或代码块标记。")

        prompt = "\n".join(lines)
        return pil_image, prompt, None

    def batch_describe(
        self,
        image: np.ndarray,
        defects: List[Dict[str, Any]],
        batched: bool = True,
    ) -> List[VLMDefectReport]:
        """
        Generate VLM reports for multiple detected defects using local model.

        Args:
            image: Original full image (BGR)
            defects: List of defect dicts with bbox, confidence, measurements
            batched: describe all defects in one batched decode. Turns N full
                generations into one prefill plus one N-sequence decode, which is
                the difference between ~15 s and ~1.5 s per extra detection.
                Falls back to the sequential path on any failure.

        Returns:
            List of VLMDefectReport
        """
        if batched and len(defects) > 1:
            try:
                return self._batch_describe_impl(image, defects)
            except Exception as exc:  # noqa: BLE001 - a slow report beats no report
                print(f"Batched VLM describe failed ({exc}); using sequential path")

        reports = []
        for idx, defect in enumerate(defects):
            context = {
                "bbox": defect.get("bbox", {}),
                "confidence": round(defect.get("confidence", 0) * 100, 1),
                "measurement_summary": defect.get("measurement_summary", {}),
                "scene": defect.get("scene", {}),
            }
            report = self.describe_defect(image, f"DEFECT_{idx+1}", context)
            reports.append(report)
        return reports

    def _batch_describe_impl(
        self,
        image: np.ndarray,
        defects: List[Dict[str, Any]],
        max_new_tokens: Optional[int] = None,
    ) -> List[VLMDefectReport]:
        """Single-decoder-pass variant of :meth:`describe_defect`."""
        crops: List[Image.Image] = []
        prompts: List[str] = []
        for defect in defects:
            context = {
                "bbox": defect.get("bbox", {}),
                "confidence": round(defect.get("confidence", 0) * 100, 1),
                "measurement_summary": defect.get("measurement_summary", {}),
                "scene": defect.get("scene", {}),
            }
            pil_image, prompt, error = self._build_defect_prompt(image, context)
            if error or pil_image is None:
                continue
            crops.append(pil_image)
            prompts.append(prompt)

        if not crops:
            return []

        texts = self._generate(
            crops, prompts,
            system_prompt="你是一名岩石力学与工程地质领域的资深专家。",
            max_new_tokens=max_new_tokens or self.token_budget, greedy=True, stop_on_json=False,
        )

        reports = []
        for idx, text in enumerate(texts):
            parsed = self._parse_json_response(text)
            reports.append(VLMDefectReport(
                defect_id=f"DEFECT_{idx + 1}",
                description=parsed.get("description", ""),
                morphology=parsed.get("morphology", "未知"),
                crack_type=parsed.get("crack_type", "未知"),
                severity=parsed.get("severity", "未知"),
                possible_causes=parsed.get("possible_causes", []),
                technical_basis=parsed.get("technical_basis", ""),
                handling_suggestion=parsed.get("handling_suggestion", ""),
                risk_assessment=parsed.get("risk_assessment", ""),
                confidence=1.0,
                raw_response=text,
            ))
        return reports


class RealTimeAuditor:
    """
    Optimized auditor for real-time现场实时审核
    Uses batch processing and caching for low-latency inference
    """

    def __init__(self, qwen_auditor: QwenAuditor, max_batch_size: int = 4):
        """
        Initialize real-time auditor

        Args:
            qwen_auditor: QwenAuditor instance
            max_batch_size: Maximum batch size for processing
        """
        self.auditor = qwen_auditor
        self.max_batch_size = max_batch_size
        self.cache = {}

    def audit_batch(
        self,
        image: np.ndarray,
        detections: List[Dict]
    ) -> List[AuditResult]:
        """
        Audit a batch of detections for real-time processing

        Args:
            image: Original image (BGR)
            detections: List of detections

        Returns:
            List of audit results
        """
        if not detections:
            return []

        # Prepare all cropped images
        cropped_images = []
        for det in detections:
            cropped = self.auditor._prepare_cropped_image(image, det)
            cropped_images.append(cropped)

        # Process in batches
        results = []
        for i in range(0, len(detections), self.max_batch_size):
            batch_dets = detections[i:i + self.max_batch_size]
            batch_imgs = cropped_images[i:i + self.max_batch_size]

            for det, img in zip(batch_dets, batch_imgs):
                result = self.auditor.audit_detection(
                    image, det, img, prompt_name="comprehensive_audit"
                )
                results.append(result)

        return results

    def quick_filter(
        self,
        image: np.ndarray,
        detections: List[Dict]
    ) -> List[Dict]:
        """
        Quick false-positive filtering for real-time use
        Lower latency but less detailed analysis

        Args:
            image: Original image
            detections: List of detections

        Returns:
            Filtered detections
        """
        filtered = []

        for det in detections:
            cropped = self.auditor._prepare_cropped_image(image, det)
            result = self.auditor.audit_detection(
                image, det, cropped, prompt_name="authenticity_check"
            )

            if result.is_valid_crack:
                det["audit"] = {
                    "is_valid": True,
                    "severity": result.severity,
                    "confidence": result.confidence,
                }
                filtered.append(det)

        return filtered


def main():
    """Test function for QwenAuditor"""
    import argparse

    parser = argparse.ArgumentParser(description="Qwen-VL Crack Auditor")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-VL-2B-Instruct",
                       help="Model path")
    parser.add_argument("--image", type=str, required=True,
                       help="Test image path")
    parser.add_argument("--config", type=str, default=None,
                       help="Audit config path")

    args = parser.parse_args()

    # Load test image
    image = cv2.imread(args.image)
    if image is None:
        print(f"Cannot load image: {args.image}")
        return

    # Create dummy bbox for testing
    h, w = image.shape[:2]
    bbox = {
        "x1": w // 4,
        "y1": h // 4,
        "x2": 3 * w // 4,
        "y2": 3 * h // 4
    }

    # Initialize auditor
    auditor = QwenAuditor(args.model, args.config)

    # Prepare cropped image
    cropped = auditor._prepare_cropped_image(image, bbox)

    # Load model and run audit
    auditor.load_model()

    print("\nRunning audit...")
    result = auditor.audit_detection(image, bbox, cropped)

    print("\nAudit Result:")
    print(f"  Valid Crack: {result.is_valid_crack}")
    print(f"  Type: {result.crack_type}")
    print(f"  Severity: {result.severity}")
    print(f"  Immediate Repair: {result.needs_immediate_repair}")
    print(f"  Confidence: {result.confidence:.2f}")
    print(f"  Action: {result.recommended_action}")
    print(f"  Notes: {result.notes}")


if __name__ == "__main__":
    main()
