import json
import time
import uuid
import re
from io import BytesIO
from datetime import datetime

import pandas as pd
import requests
import streamlit as st
from openai import OpenAI

# ===================== 模型调用配置（本次只改这里） =====================
BASE_URL = "https://api-inference.modelscope.cn/v1"

# 候选仅作尝试，模型会动态上下架，最终以魔搭 API-Inference 页面和真实返回为准
MODEL_CANDIDATES = [
    "ZhipuAI/GLM-4.7-Flash",
    "ERNIE-4.5-0.3B-PT",
    "ERNIE-4.5-21B-A3B-PT",
    "Intern-S1-mini",
    "meituan-longcat/LongCat-Flash-Lite",
]

MODEL_NOT_FOUND_KEYWORDS = [
    "model not found",
    "invalid model",
    "no such model",
    "model_not_found",
    "does not exist",
    "model is not found",
]

st.set_page_config(page_title="AI 刷题工具", layout="wide")

# ===================== Session 初始化 =====================
def init_state():
    defaults = {
        "banks": {},
        "current_bank_id": None,
        "answer_record": {},
        "error_set": [],
        "current_index": 0,
        "unlocked": {},
        "remembered_model": None,
        "models_cache": None,
        "models_cache_time": 0,
        "pending_questions": [],
        "pending_meta": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_state()

# ===================== Token / 模型核心 =====================
def get_api_token():
    return (
        st.secrets.get("API_KEY", "")
        or st.secrets.get("MODEL_SCOPE_TOKEN", "")
        or ""
    )


def fetch_available_models(force=False):
    now = time.time()
    if (
        not force
        and st.session_state.models_cache is not None
        and now - st.session_state.models_cache_time < 1800
    ):
        return st.session_state.models_cache

    token = get_api_token()
    if not token:
        return []

    try:
        resp = requests.get(
            f"{BASE_URL}/models",
            headers={"Authorization": f"Bearer {token}"},
            timeout=20,
        )
        if resp.status_code == 200:
            data = resp.json().get("data", [])
            names = []
            for item in data:
                mid = item.get("id") or item.get("model") or item.get("name")
                if mid:
                    names.append(mid)
            st.session_state.models_cache = names
            st.session_state.models_cache_time = now
            return names
    except Exception:
        pass

    # 拉清单失败不直接判死，交给真实调用判断
    return []


def is_model_not_found_error(exc):
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status == 404:
        return True
    text = str(exc).lower()
    return any(k in text for k in MODEL_NOT_FOUND_KEYWORDS)


def get_ordered_models():
    available = fetch_available_models()
    ordered = []

    remembered = st.session_state.remembered_model
    if remembered:
        ordered.append(remembered)

    for model in MODEL_CANDIDATES:
        if model not in ordered:
            ordered.append(model)

    for model in available:
        if model not in ordered:
            ordered.append(model)

    return ordered


def call_model(messages, temperature=0.3, max_tokens=4096):
    token = get_api_token()
    if not token:
        raise RuntimeError(
            "请在 Streamlit Secrets 配置 API_KEY 或 MODEL_SCOPE_TOKEN。"
        )

    client = OpenAI(
        base_url=BASE_URL,
        api_key=token,
        timeout=120,
    )

    last_error = None
    for model in get_ordered_models():
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            st.session_state.remembered_model = model
            return resp.choices[0].message.content, model
        except Exception as exc:
            last_error = exc
            if is_model_not_found_error(exc):
                if st.session_state.remembered_model == model:
                    st.session_state.remembered_model = None
                st.warning(f"模型 {model} 已不可用，正在尝试下一个模型。")
                time.sleep(1)
                continue
            # 401 / 403 / 429 / 超时 / 额度不足不自动切模型
            raise

    raise RuntimeError(f"所有候选模型均调用失败，最后错误：{last_error}")

# ===================== 文件读取 =====================
def extract_file_text(uploaded):
    name = uploaded.name.lower()
    raw = uploaded.read()
    text = ""

    if name.endswith(".txt"):
        text = raw.decode("utf-8", errors="ignore")
    elif name.endswith(".pdf"):
        from PyPDF2 import PdfReader
        reader = PdfReader(BytesIO(raw))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif name.endswith(".docx"):
        from docx import Document
        doc = Document(BytesIO(raw))
        text = "\n".join(p.text for p in doc.paragraphs)
    elif name.endswith(".pptx"):
        from pptx import Presentation
        prs = Presentation(BytesIO(raw))
        parts = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    parts.append(shape.text)
        text = "\n".join(parts)
    else:
        raise ValueError("仅支持 TXT / PDF / DOCX / PPTX；图片请先 OCR 粘贴文字。")

    return text.strip()

# ===================== JSON 解析 =====================
def parse_json_lenient(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    return json.loads(text)

# ===================== AI：预估题数 =====================
def analyze_material(source_text):
    prompt = [
        {"role": "system", "content": "你是题库规划助手，只输出 JSON。"},
        {
            "role": "user",
            "content": f"""
根据下面学习材料，给出建议总题数 recommend_total（整数，不要超过材料合理容量），
以及知识点列表 knowledge_points（简短，10 条以内）。
输出格式：{{"recommend_total": 30, "knowledge_points": ["..."]}}

材料：
{source_text[:12000]}
""",
        },
    ]
    content, model = call_model(prompt, temperature=0.2, max_tokens=1200)
    data = parse_json_lenient(content)
    return int(data.get("recommend_total", 30)), data.get("knowledge_points", []), model

# ===================== AI：分批出题 =====================
def generate_questions(source_text, count, knowledge_points, extra_req):
    kp_text = "、".join(knowledge_points) if knowledge_points else "自行覆盖主要内容"
    prompt = [
        {"role": "system", "content": "你是出题助手，严格输出 JSON，不要解释。"},
        {
            "role": "user",
            "content": f"""
基于材料出 {count} 道题，覆盖知识点：{kp_text}。
补充要求：{extra_req}

题型支持：single / multiple / judge / fill / essay。
字段：
title 题干
type 题型
options 选项数组（判断题可为空数组）
answer 答案：单选写选项文本；多选用 || 分隔；判断 true/false；填空写答案；简答写参考答案
analysis 解析
category 分类

输出：{{"questions": [ ... ]}}

材料：
{source_text[:12000]}
""",
        },
    ]
    content, model = call_model(prompt, temperature=0.4, max_tokens=6000)
    data = parse_json_lenient(content)
    questions = data.get("questions", [])
    cleaned = []
    for q in questions:
        if not isinstance(q, dict):
            continue
        q.setdefault("title", "题干缺失")
        q.setdefault("type", "single")
        q.setdefault("options", [])
        q.setdefault("answer", "")
        q.setdefault("analysis", "")
        q.setdefault("category", "")
        cleaned.append(q)
    return cleaned, model

# ===================== 题库操作 =====================
def create_bank(name, source_text="", target_total=0, knowledge_points=None):
    bank_id = str(uuid.uuid4())
    st.session_state.banks[bank_id] = {
        "name": name,
        "questions": [],
        "source_text": source_text,
        "target_total": target_total,
        "knowledge_points": knowledge_points or [],
        "created_at": datetime.now().isoformat(),
    }
    st.session_state.current_bank_id = bank_id
    st.session_state.current_index = 0
    st.session_state.unlocked[bank_id] = 0
    return bank_id


def current_bank():
    bid = st.session_state.current_bank_id
    return st.session_state.banks.get(bid) if bid else None


def add_questions(bank_id, questions):
    bank = st.session_state.banks[bank_id]
    existing_titles = {q.get("title", "") for q in bank["questions"]}
    for q in questions:
        if q.get("title") not in existing_titles:
            bank["questions"].append(q)


def delete_question(bank_id, index):
    bank = st.session_state.banks[bank_id]
    if 0 <= index < len(bank["questions"]):
        bank["questions"].pop(index)

# ===================== 判题 =====================
def normalize_answer(s):
    return str(s).strip().lower().replace(" ", "")


def check_answer(q, user_answer):
    qtype = q.get("type", "single")
    right = q.get("answer", "")

    if qtype == "multiple":
        right_set = set(normalize_answer(x) for x in str(right).split("||"))
        user_set = set(normalize_answer(x) for x in user_answer)
        return right_set == user_set
    if qtype == "judge":
        return normalize_answer(user_answer) == normalize_answer(right)
    if qtype == "essay":
        return None
    return normalize_answer(user_answer) == normalize_answer(right)

# ===================== 备份 / 导入 =====================
def export_full_backup():
    payload = {
        "version": 2,
        "bank_list": st.session_state.banks,
        "answer_record": st.session_state.answer_record,
        "error_set": st.session_state.error_set,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def import_full_backup(raw):
    data = json.loads(raw)
    st.session_state.banks = data.get("bank_list", {})
    st.session_state.answer_record = data.get("answer_record", {})
    st.session_state.error_set = data.get("error_set", [])
    if st.session_state.banks:
        st.session_state.current_bank_id = next(iter(st.session_state.banks))


def questions_to_df(questions):
    rows = []
    for q in questions:
        rows.append({
            "title": q.get("title", ""),
            "type": q.get("type", ""),
            "options": "||".join(q.get("options", [])),
            "answer": q.get("answer", ""),
            "analysis": q.get("analysis", ""),
            "category": q.get("category", ""),
        })
    return pd.DataFrame(rows)


def import_questions_from_df(df):
    questions = []
    for _, row in df.iterrows():
        q = {
            "title": str(row.get("title", "题干缺失")),
            "type": str(row.get("type", "single")),
            "options": [x for x in str(row.get("options", "")).split("||") if x],
            "answer": str(row.get("answer", "")),
            "analysis": str(row.get("analysis", "")),
            "category": str(row.get("category", "")),
        }
        questions.append(q)
    return questions

# ===================== 侧边栏 =====================
with st.sidebar:
    st.title("刷题工具")
    if get_api_token():
        st.success("已读取 Token")
    else:
        st.error("未读取到 Token")

    st.write("当前模型：", st.session_state.remembered_model or "尚未确定")
    if st.button("清除记住的模型"):
        st.session_state.remembered_model = None
        st.rerun()

    st.divider()
    page = st.radio("页面", ["AI 出题", "章节/题库练习", "错题本", "外部题库/备份导入"])

# ===================== AI 出题页 =====================
if page == "AI 出题":
    st.header("AI 出题（预估总题数 + 分批追加）")

    bank = current_bank()
    if bank:
        st.subheader(f"当前题库：{bank['name']}")
        st.write(f"已入库 {len(bank['questions'])} / 目标 {bank['target_total']}")
        remain = max(bank["target_total"] - len(bank["questions"]), 0)
        st.write(f"距离目标还差：{remain}")

    uploaded = st.file_uploader("上传学习资料", type=["txt", "pdf", "docx", "pptx"])
    paste_text = st.text_area("或直接粘贴材料", height=220)

    source_text = ""
    if uploaded:
        try:
            source_text = extract_file_text(uploaded)
        except Exception as e:
            st.error(f"文件读取失败：{e}")
    elif paste_text:
        source_text = paste_text

    if st.button("分析资料并预估总题数"):
        if not source_text:
            st.warning("请先上传或粘贴材料。")
        else:
            with st.spinner("正在分析资料..."):
                try:
                    total, kps, used_model = analyze_material(source_text)
                    if not bank:
                        create_bank("新题库", source_text, total, kps)
                    else:
                        bank["source_text"] = source_text
                        bank["target_total"] = total
                        bank["knowledge_points"] = kps
                    st.success(f"预估完成：{total} 题，使用 {used_model}")
                    st.rerun()
                except Exception as e:
                    st.error(str(e))

    if bank:
        count = st.slider("本批生成数量", 1, 30, 10)
        extra_req = st.text_area("补充出题要求", "覆盖材料中的不同知识点，不要机械重复。")

        if st.button("生成这一批"):
            with st.spinner("正在出题..."):
                try:
                    qs, used_model = generate_questions(
                        bank["source_text"],
                        count,
                        bank.get("knowledge_points", []),
                        extra_req,
                    )
                    st.session_state.pending_questions = qs
                    st.session_state.pending_meta = {"model": used_model}
                    st.success(f"生成 {len(qs)} 题，来自 {used_model}，预览后确认入库。")
                except Exception as e:
                    st.error(str(e))

        if st.session_state.pending_questions:
            st.subheader("本批预览")
            for i, q in enumerate(st.session_state.pending_questions):
                st.write(f"{i+1}. {q.get('title')}")
            c1, c2 = st.columns(2)
            if c1.button("确认入库并追加"):
                add_questions(st.session_state.current_bank_id, st.session_state.pending_questions)
                st.session_state.pending_questions = []
                st.rerun()
            if c2.button("放弃本批"):
                st.session_state.pending_questions = []
                st.rerun()

# ===================== 练习页 =====================
elif page == "章节/题库练习":
    st.header("题库练习")
    if not st.session_state.banks:
        st.info("还没有题库。")
    else:
        bank_id = st.selectbox(
            "选择题库",
            list(st.session_state.banks.keys()),
            format_func=lambda x: st.session_state.banks[x]["name"],
        )
        bank = st.session_state.banks[bank_id]
        qs = bank["questions"]
        st.write(f"{bank['name']}：共 {len(qs)} 题")

        if qs:
            max_unlock = st.session_state.unlocked.get(bank_id, 0)
            idx = st.number_input(
                "题号",
                min_value=0,
                max_value=len(qs)-1,
                value=min(st.session_state.current_index, max_unlock),
            )
            st.session_state.current_index = int(idx)
            q = qs[st.session_state.current_index]

            st.subheader(f"第 {st.session_state.current_index + 1} 题")
            st.write(q.get("title"))
            qtype = q.get("type")

            user_answer = None
            if qtype == "single":
                user_answer = st.radio("答案", q.get("options", []))
            elif qtype == "multiple":
                user_answer = st.multiselect("答案", q.get("options", []))
            elif qtype == "judge":
                user_answer = st.radio("判断", ["true", "false"])
            elif qtype == "fill":
                user_answer = st.text_input("填写答案")
            else:
                user_answer = st.text_area("你的作答（简答手动判分）")

            if st.button("提交"):
                result = check_answer(q, user_answer)
                key = f"{bank_id}_{st.session_state.current_index}"
                st.session_state.answer_record[key] = {
                    "user": user_answer,
                    "result": result,
                    "time": datetime.now().isoformat(),
                }

                if result is True:
                    st.success("答对")
                    if key in st.session_state.error_set:
                        st.session_state.error_set.remove(key)
                elif result is False:
                    st.error("答错")
                    if key not in st.session_state.error_set:
                        st.session_state.error_set.append(key)
                else:
                    st.warning("简答请对照参考答案手动判断")

                if st.session_state.current_index + 1 > max_unlock:
                    st.session_state.unlocked[bank_id] = st.session_state.current_index + 1
                st.write("解析：", q.get("analysis", ""))
                st.write("参考答案：", q.get("answer", ""))

            c1, c2, c3 = st.columns(3)
            if c1.button("上一题") and st.session_state.current_index > 0:
                st.session_state.current_index -= 1
                st.rerun()
            if c2.button("下一题"):
                if st.session_state.current_index < st.session_state.unlocked.get(bank_id, 0):
                    st.session_state.current_index += 1
                    st.rerun()
                else:
                    st.warning("请先提交当前题解锁下一题。")
            if c3.button("删除本题"):
                delete_question(bank_id, st.session_state.current_index)
                st.rerun()

            st.subheader("答题卡")
            cols = st.columns(min(len(qs), 10))
            for i in range(len(qs)):
                key = f"{bank_id}_{i}"
                rec = st.session_state.answer_record.get(key)
                if key in st.session_state.error_set:
                    color = "🔴"
                elif rec and rec.get("result") is True:
                    color = "🟢"
                elif rec and rec.get("result") is None:
                    color = "🟡"
                else:
                    color = "⚪"
                if cols[i % len(cols)].button(f"{color}{i+1}", key=f"card_{i}"):
                    if i <= st.session_state.unlocked.get(bank_id, 0):
                        st.session_state.current_index = i
                        st.rerun()

# ===================== 错题本 =====================
elif page == "错题本":
    st.header("错题本")
    if not st.session_state.error_set:
        st.info("暂无错题。")
    else:
        for key in st.session_state.error_set:
            bank_id, idx = key.rsplit("_", 1)
            bank = st.session_state.banks.get(bank_id)
            if not bank:
                continue
            q = bank["questions"][int(idx)]
            st.write(f"- [{bank['name']}] {q.get('title')}")
            with st.expander("查看详情"):
                st.write("答案：", q.get("answer"))
                st.write("解析：", q.get("analysis"))
                if st.button("移出错题本", key=f"remove_{key}"):
                    st.session_state.error_set.remove(key)
                    st.rerun()

# ===================== 导入导出 =====================
else:
    st.header("外部题库 / 完整备份")

    st.subheader("导出当前题库 Excel/CSV")
    bank = current_bank()
    if bank:
        df = questions_to_df(bank["questions"])
        st.download_button(
            "下载 CSV",
            df.to_csv(index=False).encode("utf-8-sig"),
            "questions.csv",
        )
        buffer = BytesIO()
        df.to_excel(buffer, index=False)
        st.download_button("下载 Excel", buffer.getvalue(), "questions.xlsx")

    st.subheader("导入 Excel/CSV 到当前题库")
    up = st.file_uploader("选择文件", type=["csv", "xlsx"])
    if up and bank:
        if up.name.endswith(".csv"):
            df = pd.read_csv(up)
        else:
            df = pd.read_excel(up)
        qs = import_questions_from_df(df)
        add_questions(st.session_state.current_bank_id, qs)
        st.success(f"导入 {len(qs)} 题")

    st.subheader("完整备份 JSON")
    st.download_button(
        "导出完整备份",
        export_full_backup().encode("utf-8"),
        "full_backup.json",
    )
    backup_file = st.file_uploader("导入完整备份", type=["json"])
    if backup_file:
        import_full_backup(backup_file.read().decode("utf-8"))
        st.success("备份已恢复")
        st.rerun()
