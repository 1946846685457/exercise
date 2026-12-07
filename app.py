import streamlit as st
import pandas as pd
import json
import re
import time
import requests
from io import BytesIO
from PyPDF2 import PdfReader
from docx import Document
from pptx import Presentation
from openai import OpenAI, APIError

st.set_page_config(page_title="AI刷题工具", layout="wide")

# ==================== 魔搭配置 ====================
PROVIDER_BASE_URL = "https://api-inference.modelscope.cn/v1"

# 候选模型按顺序尝试；实际使用前会通过 /v1/models 过滤
PRIMARY_MODEL = "Qwen/Qwen2.5-7B-Instruct"
FALLBACK_ORDER = [
    "Qwen/Qwen3-8B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
]

CLIENT_TIMEOUT = 90
MAX_RETRIES = 1
REASONING_MAX_TOKENS = 3000
NORMAL_MAX_TOKENS = 1200
MODEL_CACHE_TTL = 30 * 60

ERROR_BANK_NAME = "❌ 错题本"
ACTIVE_MODEL_KEY = "active_model"
MODEL_MSG_KEY = "model_switch_msg"
MODEL_CACHE_KEY = "live_model_cache"
MODEL_CACHE_EXPIRE_KEY = "live_model_cache_expire"

TYPE_MAP = {
    "single": "单选题",
    "multiple": "多选题",
    "judge": "判断题",
    "fill": "填空题",
    "essay": "简答题"
}

REQUIRED_FIELDS = ["title", "type", "options", "answer", "analysis", "category"]


# ==================== 初始化 ====================
def make_empty_bank():
    return {
        "questions": [],
        "source_text": "",
        "target_total": None,
        "knowledge_points": []
    }


def normalize_bank(raw):
    """兼容旧版直接保存题目列表的题库格式。"""
    if isinstance(raw, list):
        return {
            "questions": raw,
            "source_text": "",
            "target_total": None,
            "knowledge_points": []
        }

    if isinstance(raw, dict):
        bank = make_empty_bank()
        bank["questions"] = raw.get("questions", [])
        bank["source_text"] = raw.get("source_text", "")
        bank["target_total"] = raw.get("target_total")
        bank["knowledge_points"] = raw.get("knowledge_points", [])
        return bank

    return make_empty_bank()


def init_session():
    if "bank_list" not in st.session_state:
        st.session_state.bank_list = {ERROR_BANK_NAME: make_empty_bank()}
    else:
        st.session_state.bank_list = {
            name: normalize_bank(bank)
            for name, bank in st.session_state.bank_list.items()
        }

    if ERROR_BANK_NAME not in st.session_state.bank_list:
        st.session_state.bank_list[ERROR_BANK_NAME] = make_empty_bank()

    if "current_bank" not in st.session_state:
        st.session_state.current_bank = None
    if "answer_record" not in st.session_state:
        st.session_state.answer_record = {}
    if "error_set" not in st.session_state:
        st.session_state.error_set = set()
    if "current_q_idx" not in st.session_state:
        st.session_state.current_q_idx = 0
    if ACTIVE_MODEL_KEY not in st.session_state:
        st.session_state[ACTIVE_MODEL_KEY] = None
    if MODEL_MSG_KEY not in st.session_state:
        st.session_state[MODEL_MSG_KEY] = ""
    if MODEL_CACHE_KEY not in st.session_state:
        st.session_state[MODEL_CACHE_KEY] = None
    if MODEL_CACHE_EXPIRE_KEY not in st.session_state:
        st.session_state[MODEL_CACHE_EXPIRE_KEY] = 0.0


init_session()


# ==================== 模型三层降级 ====================
def fetch_live_model_list(token):
    """第一层：获取可用模型，结果缓存30分钟。"""
    now = time.time()
    cached = st.session_state[MODEL_CACHE_KEY]

    if cached is not None and now < st.session_state[MODEL_CACHE_EXPIRE_KEY]:
        return cached

    headers = {"Authorization": f"Bearer {token}"}
    resp = requests.get(
        f"{PROVIDER_BASE_URL}/models",
        headers=headers,
        timeout=CLIENT_TIMEOUT
    )
    resp.raise_for_status()
    data = resp.json()

    live_ids = [item["id"] for item in data.get("data", [])]
    st.session_state[MODEL_CACHE_KEY] = live_ids
    st.session_state[MODEL_CACHE_EXPIRE_KEY] = now + MODEL_CACHE_TTL
    return live_ids


def is_model_not_found_error(err):
    text = str(err).lower()
    status = getattr(err, "status_code", None)

    return (
        status == 404
        or "model not found" in text
        or "invalid model" in text
        or "no such model" in text
        or "model_not_found" in text
    )


def try_models_chain(token, messages, is_reasoning=False):
    live_list = fetch_live_model_list(token)
    candidates = [PRIMARY_MODEL] + FALLBACK_ORDER
    valid_candidates = [model for model in candidates if model in live_list]

    if not valid_candidates:
        raise RuntimeError("候选模型均不在当前可用模型清单中。")

    # 第三层：优先使用上次成功的模型
    active = st.session_state[ACTIVE_MODEL_KEY]
    if active and active in valid_candidates:
        ordered = [active] + [
            model for model in valid_candidates if model != active
        ]
    else:
        ordered = valid_candidates

    last_error = None

    for model_id in ordered:
        try:
            client = OpenAI(
                base_url=PROVIDER_BASE_URL,
                api_key=token,
                timeout=CLIENT_TIMEOUT,
                max_retries=MAX_RETRIES
            )

            response = client.chat.completions.create(
                model=model_id,
                messages=messages,
                max_tokens=REASONING_MAX_TOKENS if is_reasoning else NORMAL_MAX_TOKENS,
                stream=False
            )

            if st.session_state[ACTIVE_MODEL_KEY] != model_id:
                st.session_state[MODEL_MSG_KEY] = (
                    f"原模型已不可用，已自动切到：{model_id}"
                )

            st.session_state[ACTIVE_MODEL_KEY] = model_id
            return response

        except APIError as err:
            last_error = err

            # 第二层：只有模型不存在时才切换
            if is_model_not_found_error(err):
                st.session_state[MODEL_MSG_KEY] = (
                    f"{model_id} 不可用，正在尝试下一个模型。"
                )
                continue

            # 401、429、超时等错误不自动切换模型
            raise

    raise RuntimeError(f"所有候选模型均调用失败：{last_error}")


# ==================== 文件读取 ====================
def read_text_from_file(uploaded_file):
    name = uploaded_file.name.lower()
    text = ""

    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    elif name.endswith(".docx"):
        doc = Document(uploaded_file)
        for para in doc.paragraphs:
            text += para.text + "\n"

    elif name.endswith(".pptx"):
        prs = Presentation(uploaded_file)
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text += shape.text + "\n"

    elif name.endswith(".txt"):
        text = uploaded_file.read().decode("utf-8", errors="ignore")

    return text


# ==================== 题目解析与导入导出 ====================
def normalize_question(q):
    if not isinstance(q, dict):
        return None

    q.setdefault("title", "题干缺失")
    q.setdefault("type", "essay")
    q.setdefault("options", "")
    q.setdefault("answer", "")
    q.setdefault("analysis", "")
    q.setdefault("category", "未分类")

    for field in REQUIRED_FIELDS:
        if q[field] is None:
            q[field] = ""
        q[field] = str(q[field])

    if q["type"] not in TYPE_MAP:
        q["type"] = "essay"

    return q


def parse_question_json(raw):
    try:
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return []

        arr = json.loads(match.group())
        result = []

        for item in arr:
            question = normalize_question(item)
            if question:
                result.append(question)

        return result
    except Exception:
        return []


def import_table(file):
    name = file.name.lower()

    if name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)

    df = df.fillna("")
    result = []

    for _, row in df.iterrows():
        question = normalize_question({
            "title": row.get("title", "题干缺失"),
            "type": row.get("type", "essay"),
            "options": row.get("options", ""),
            "answer": row.get("answer", ""),
            "analysis": row.get("analysis", ""),
            "category": row.get("category", "未分类")
        })
        result.append(question)

    return result


def export_excel(question_list):
    df = pd.DataFrame(question_list, columns=REQUIRED_FIELDS)
    buffer = BytesIO()
    df.to_excel(buffer, index=False, engine="openpyxl")
    buffer.seek(0)
    return buffer


def export_csv(question_list):
    df = pd.DataFrame(question_list, columns=REQUIRED_FIELDS)
    return df.to_csv(index=False, encoding="utf-8-sig")


def export_full_backup():
    backup = {
        "version": 2,
        "bank_list": st.session_state.bank_list,
        "answer_record": st.session_state.answer_record,
        "error_set": list(st.session_state.error_set)
    }
    return json.dumps(backup, ensure_ascii=False, indent=2)


def import_full_backup(json_str):
    data = json.loads(json_str)

    bank_list = data.get("bank_list", {})
    st.session_state.bank_list = {
        name: normalize_bank(bank)
        for name, bank in bank_list.items()
    }

    if ERROR_BANK_NAME not in st.session_state.bank_list:
        st.session_state.bank_list[ERROR_BANK_NAME] = make_empty_bank()

    st.session_state.answer_record = data.get("answer_record", {})
    st.session_state.error_set = set(data.get("error_set", []))
    st.session_state.current_q_idx = 0


# ==================== 错题本 ====================
def add_to_error_bank(question):
    questions = st.session_state.bank_list[ERROR_BANK_NAME]["questions"]

    exists = any(
        item["title"] == question["title"]
        and item["answer"] == question["answer"]
        for item in questions
    )

    if not exists:
        questions.append(question)


def remove_from_error_bank(question):
    questions = st.session_state.bank_list[ERROR_BANK_NAME]["questions"]

    st.session_state.bank_list[ERROR_BANK_NAME]["questions"] = [
        item for item in questions
        if not (
            item["title"] == question["title"]
            and item["answer"] == question["answer"]
        )
    ]


# ==================== 统计 ====================
def get_category_stats(question_list):
    stats = {}
    for question in question_list:
        category = question["category"] or "未分类"
        stats[category] = stats.get(category, 0) + 1
    return stats


def get_type_stats(question_list):
    stats = {}
    for question in question_list:
        question_type = question["type"]
        stats[question_type] = stats.get(question_type, 0) + 1
    return stats


# ==================== 答题卡与做题区 ====================
def render_answer_grid(question_list, bank_key):
    st.markdown("#### 📋 题号答题卡")
    columns = st.columns(15)

    for index, question in enumerate(question_list):
        record_key = f"{bank_key}_{index}"

        if record_key in st.session_state.answer_record:
            value = st.session_state.answer_record[record_key]
            if value is True:
                icon = "✅"
                background = "#d4edda"
            elif value is False:
                icon = "❌"
                background = "#f8d7da"
            else:
                icon = "✓"
                background = "#fff3cd"
        else:
            icon = "⬜"
            background = "#ffffff"

        border = "border:2px solid #000;" if index == st.session_state.current_q_idx else ""
        style = f"background-color:{background};{border}"

        with columns[index % 15]:
            if st.button(
                f"{index + 1}{icon}",
                key=f"grid_{bank_key}_{index}",
                help=f"跳转到第{index + 1}题"
            ):
                st.session_state.current_q_idx = index
                st.rerun()

    st.caption("白色：未做｜绿色：答对｜红色：答错｜黄色：简答已提交")


def render_single_question(question, index, bank_key):
    record_key = f"{bank_key}_{index}"
    submitted = record_key in st.session_state.answer_record

    st.subheader(f"{index + 1}. {question['title']}")

    question_type = question["type"]
    options = question["options"].split("||") if question["options"] else []
    user_answer = ""

    if question_type == "single":
        user_answer = st.radio(
            "选项",
            options,
            key=record_key,
            index=None
        ) or ""

    elif question_type == "multiple":
        selected = st.multiselect("选项", options, key=record_key)
        user_answer = "||".join(selected)

    elif question_type == "judge":
        selected = st.radio(
            "判断",
            ["正确", "错误"],
            key=record_key,
            index=None
        )
        user_answer = "true" if selected == "正确" else "false"

    elif question_type == "fill":
        user_answer = st.text_input("你的答案", key=record_key)

    else:
        user_answer = st.text_area("简答作答", key=record_key)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button("提交核对", key=record_key + "_submit", disabled=submitted):
            if question_type in ("single", "multiple", "judge"):
                is_correct = user_answer == question["answer"]
                st.session_state.answer_record[record_key] = is_correct

                if not is_correct:
                    st.session_state.error_set.add(record_key)
                    add_to_error_bank(question)
                    st.error("回答错误，已自动加入错题本。")
                else:
                    st.success("回答正确。")

            else:
                # 简答不自动判分，只记录为已提交
                st.session_state.answer_record[record_key] = None
                st.info("简答已提交，请自行对照参考答案和解析。")

            st.rerun()

    with col2:
        if st.button("手动标记错题", key=record_key + "_mark"):
            st.session_state.error_set.add(record_key)
            add_to_error_bank(question)
            st.warning("已加入错题本。")
            st.rerun()

    with col3:
        if st.button("移出错题本", key=record_key + "_remove"):
            st.session_state.error_set.discard(record_key)
            remove_from_error_bank(question)
            st.info("已从错题本移除。")
            st.rerun()

    with col4:
        if st.button("查看解析", key=record_key + "_analysis"):
            st.write(f"参考答案：{question['answer']}")
            st.write(f"解析：{question['analysis']}")

    st.divider()


def render_navigation(total):
    col1, col2 = st.columns(2)

    with col1:
        if st.button("← 上一题") and st.session_state.current_q_idx > 0:
            st.session_state.current_q_idx -= 1
            st.rerun()

    current_key = (
        f"{st.session_state.current_bank}_{st.session_state.current_q_idx}"
    )
    can_next = current_key in st.session_state.answer_record

    with col2:
        if st.button(
            "下一题 →",
            disabled=not can_next or st.session_state.current_q_idx >= total - 1
        ):
            st.session_state.current_q_idx += 1
            st.rerun()


# ==================== 侧边栏 ====================
token = st.secrets.get("MODEL_SCOPE_TOKEN", "")

st.sidebar.markdown("### 🤖 模型状态")

if st.session_state[MODEL_MSG_KEY]:
    st.sidebar.info(st.session_state[MODEL_MSG_KEY])

if st.session_state[ACTIVE_MODEL_KEY]:
    st.sidebar.write(f"当前模型：`{st.session_state[ACTIVE_MODEL_KEY]}`")

st.sidebar.write(f"备选模型数量：{len(FALLBACK_ORDER)}")

if st.sidebar.button("清除记住的模型"):
    st.session_state[ACTIVE_MODEL_KEY] = None
    st.session_state[MODEL_MSG_KEY] = "已清除，下次将重新筛选。"
    st.rerun()

page = st.sidebar.radio(
    "导航",
    [
        "📄 资料导入AI出题",
        "📊 外部题库/备份导入",
        "📚 按章节练习",
        "🔤 按题型练习",
        "⚙️ 题库管理 & 备份导出"
    ]
)

bank_names = list(st.session_state.bank_list.keys())

if bank_names:
    default_index = (
        bank_names.index(st.session_state.current_bank)
        if st.session_state.current_bank in bank_names
        else 0
    )

    selected_bank = st.sidebar.selectbox(
        "选择题库",
        bank_names,
        index=default_index
    )

    if selected_bank != st.session_state.current_bank:
        st.session_state.current_bank = selected_bank
        st.session_state.current_q_idx = 0


# ==================== AI出题：预估 + 分批追加 ====================
if page == "📄 资料导入AI出题":
    st.header("AI生成题目")

    tab_text, tab_file = st.tabs([
        "📝 直接粘贴纯文本",
        "📁 上传文件（pdf/docx/pptx/txt）"
    ])

    source_text = ""

    with tab_text:
        source_text = st.text_area("粘贴材料文字", height=300)

    with tab_file:
        uploaded_file = st.file_uploader(
            "上传资料",
            type=["pdf", "docx", "pptx", "txt"]
        )

        if uploaded_file:
            source_text = read_text_from_file(uploaded_file)
            st.success("文件读取完成。")

    mode = st.radio(
        "模式",
        ["新建题库", "向已有题库继续添加"]
    )

    bank_name = ""

    if mode == "新建题库":
        bank_name = st.text_input("新题库名称")
    else:
        normal_banks = [
            name for name in st.session_state.bank_list
            if name != ERROR_BANK_NAME
        ]

        if normal_banks:
            bank_name = st.selectbox("选择已有题库", normal_banks)
        else:
            st.warning("还没有普通题库，请先新建。")

    if bank_name and bank_name in st.session_state.bank_list:
        bank = st.session_state.bank_list[bank_name]
        st.info(
            f"当前已有 {len(bank['questions'])} 题；"
            f"目标 {bank['target_total'] if bank['target_total'] else '未设置'} 题。"
        )

    if source_text and bank_name and st.button("📊 分析资料并预估总题数"):
        if not token:
            st.error("请先在 Streamlit Secrets 中配置 MODEL_SCOPE_TOKEN。")
            st.stop()

        analysis_prompt = f"""
阅读下面的学习材料，评估知识点密度。
只输出严格 JSON，不要 Markdown 或多余文字。

字段：
- recommend_total：推荐总题数，整数，范围 5～80
- knowledge_points：知识点名称数组

规则：
- 内容少、知识点稀疏：5～12
- 中等篇幅：13～30
- 内容多、考点密集：31～80
- 知识点名称要简短，适合作为 category

材料：
{source_text}
"""

        with st.spinner("正在分析资料..."):
            try:
                response = try_models_chain(
                    token,
                    [{"role": "user", "content": analysis_prompt}],
                    is_reasoning=False
                )

                result_text = response.choices[0].message.content
                match = re.search(r"\{.*\}", result_text, re.DOTALL)

                if not match:
                    raise ValueError("模型没有返回有效的 JSON。")

                analysis = json.loads(match.group())

                if bank_name not in st.session_state.bank_list:
                    st.session_state.bank_list[bank_name] = make_empty_bank()

                bank = st.session_state.bank_list[bank_name]
                bank["source_text"] = source_text
                bank["target_total"] = int(analysis.get("recommend_total", 10))
                bank["knowledge_points"] = analysis.get("knowledge_points", [])

                st.success(f"建议总题数：{bank['target_total']}")
                st.write("知识点：", bank["knowledge_points"])

            except Exception as err:
                st.error(f"分析失败：{err}")

    target_total = st.number_input(
        "目标总题数",
        min_value=5,
        max_value=100,
        value=(
            st.session_state.bank_list.get(bank_name, {}).get("target_total", 10)
            if bank_name else 10
        )
    )

    batch_size = st.slider("本批生成数量", 3, 15, 5)

    custom_prompt = st.text_area(
        "补充出题要求",
        "覆盖材料中的不同知识点，不要机械重复。"
    )

    if source_text and bank_name and st.button("生成这一批"):
        if not token:
            st.error("请先在 Streamlit Secrets 中配置 MODEL_SCOPE_TOKEN。")
            st.stop()

        if bank_name not in st.session_state.bank_list:
            st.session_state.bank_list[bank_name] = make_empty_bank()

        bank = st.session_state.bank_list[bank_name]
        existing_count = len(bank["questions"])
        remaining = max(0, int(target_total) - existing_count)

        st.info(
            f"当前已有 {existing_count} 题，目标 {target_total} 题，"
            f"距离目标还有 {remaining} 题。"
        )

        prompt = f"""
参考材料：
{source_text}

优先参考这些知识点：
{bank.get('knowledge_points', [])}

任务：{custom_prompt}
本次生成 {batch_size} 道题，不要一次生成全部目标题。

输出严格 JSON 数组，字段：
title,type,options,answer,analysis,category

type 只能是 single、multiple、judge、fill、essay。
多个选项用 || 分隔。
判断题答案使用 true 或 false。
填空和简答的 options 留空。
只返回 JSON 数组，不要解释或 Markdown。
"""

        with st.spinner("正在生成本批题目..."):
            try:
                response = try_models_chain(
                    token,
                    [{"role": "user", "content": prompt}],
                    is_reasoning=True
                )

                result_text = response.choices[0].message.content
                questions = parse_question_json(result_text)

                if not questions:
                    st.warning("没有解析到有效题目，请重新生成。")
                else:
                    st.write(f"本批生成 {len(questions)} 题，请预览：")
                    st.json(questions)

                    if st.button("确认入库"):
                        bank["questions"].extend(questions)
                        st.success(
                            f"已入库。当前共 {len(bank['questions'])} / {target_total} 题。"
                        )

                        if len(bank["questions"]) >= target_total:
                            st.info("已经达到目标题数，但仍可继续追加。")

            except Exception as err:
                st.error(f"生成失败：{err}")


# ==================== 导入 ====================
elif page == "📊 外部题库/备份导入":
    st.header("导入")

    tab1, tab2 = st.tabs([
        "表格导入（CSV/Excel，追加题目）",
        "完整备份 JSON（恢复全部状态）"
    ])

    with tab1:
        uploaded_table = st.file_uploader(
            "上传题库表格",
            type=["csv", "xlsx"]
        )

        target_choices = bank_names + ["新建题库"]
        target_bank = st.selectbox("导入到哪个题库", target_choices)
        new_bank_name = ""

        if target_bank == "新建题库":
            new_bank_name = st.text_input("输入新题库名字")

        if uploaded_table and st.button("导入表格"):
            questions = import_table(uploaded_table)

            if not questions:
                st.warning("没有读到有效题目。")
            else:
                save_name = new_bank_name if target_bank == "新建题库" else target_bank

                if not save_name:
                    st.error("请填写新题库名称。")
                else:
                    if save_name not in st.session_state.bank_list:
                        st.session_state.bank_list[save_name] = make_empty_bank()

                    st.session_state.bank_list[save_name]["questions"].extend(questions)
                    st.success(f"成功导入 {len(questions)} 题。")

    with tab2:
        uploaded_json = st.file_uploader(
            "上传完整备份 JSON",
            type=["json"]
        )

        if uploaded_json and st.button("导入完整备份（覆盖当前所有）"):
            content = uploaded_json.read().decode("utf-8")
            import_full_backup(content)
            st.success("全部题库、答题进度和错题本已恢复。")
            st.rerun()


# ==================== 按章节练习 ====================
elif page == "📚 按章节练习":
    st.header("按章节练习")

    if not st.session_state.current_bank:
        st.info("请先在侧边栏选择题库。")
    else:
        all_questions = st.session_state.bank_list[
            st.session_state.current_bank
        ]["questions"]

        if not all_questions:
            st.info("该题库暂无题目。")
        else:
            category_stats = get_category_stats(all_questions)
            selected = st.selectbox(
                "选择章节",
                [f"{name}（{count}题）" for name, count in category_stats.items()]
            )

            category_name = selected.split("（")[0]
            filtered = [
                q for q in all_questions
                if (q["category"] or "未分类") == category_name
            ]

            st.subheader(f"章节：{category_name}，共 {len(filtered)} 题")
            render_answer_grid(filtered, st.session_state.current_bank)

            if st.session_state.current_q_idx < len(filtered):
                render_single_question(
                    filtered[st.session_state.current_q_idx],
                    st.session_state.current_q_idx,
                    st.session_state.current_bank
                )
                render_navigation(len(filtered))


# ==================== 按题型练习 ====================
elif page == "🔤 按题型练习":
    st.header("按题型练习")

    if not st.session_state.current_bank:
        st.info("请先在侧边栏选择题库。")
    else:
        all_questions = st.session_state.bank_list[
            st.session_state.current_bank
        ]["questions"]

        if not all_questions:
            st.info("该题库暂无题目。")
        else:
            type_stats = get_type_stats(all_questions)
            selected = st.selectbox(
                "选择题型",
                [f"{TYPE_MAP.get(key, key)}（{count}题）" for key, count in type_stats.items()]
            )

            type_key = next(
                key for key in TYPE_MAP
                if f"{TYPE_MAP[key]}（" in selected
            )

            filtered = [q for q in all_questions if q["type"] == type_key]

            st.subheader(f"{TYPE_MAP[type_key]}，共 {len(filtered)} 题")
            render_answer_grid(filtered, st.session_state.current_bank)

            if st.session_state.current_q_idx < len(filtered):
                render_single_question(
                    filtered[st.session_state.current_q_idx],
                    st.session_state.current_q_idx,
                    st.session_state.current_bank
                )
                render_navigation(len(filtered))


# ==================== 管理与导出 ====================
elif page == "⚙️ 题库管理 & 备份导出":
    st.header("题库管理、导出")

    if not st.session_state.current_bank:
        st.info("请先在侧边栏选择题库。")
    else:
        bank = st.session_state.bank_list[st.session_state.current_bank]
        questions = bank["questions"]

        st.write(
            f"当前题库：{st.session_state.current_bank}，总量：{len(questions)}"
        )

        col1, col2, col3 = st.columns(3)

        with col1:
            st.download_button(
                "📥 导出当前题库 Excel",
                export_excel(questions),
                file_name="bank.xlsx"
            )

        with col2:
            st.download_button(
                "📥 导出当前题库 CSV",
                export_csv(questions),
                file_name="bank.csv"
            )

        with col3:
            st.download_button(
                "📥 导出完整备份 JSON",
                export_full_backup(),
                file_name="full_backup.json"
            )

        st.caption(
            "Excel/CSV 用于外部刷题软件或人工整理；"
            "完整 JSON 保存所有题库、目标题数、答题进度和错题记录。"
        )

        st.divider()
        st.subheader("预览与删除")

        for index, question in enumerate(questions):
            st.write(
                f"{index + 1}. [{TYPE_MAP.get(question['type'], '未知')}] "
                f"{question['title']}"
            )

            if st.button(f"删除第 {index + 1} 题", key=f"delete_{index}"):
                questions.pop(index)

                # 删除后清理该题库旧位置对应的进度，避免题号错位
                prefix = f"{st.session_state.current_bank}_"
                st.session_state.answer_record = {
                    key: value
                    for key, value in st.session_state.answer_record.items()
                    if not key.startswith(prefix)
                }
                st.session_state.error_set = {
                    key for key in st.session_state.error_set
                    if not key.startswith(prefix)
                }
                st.session_state.current_q_idx = 0
                st.rerun()
