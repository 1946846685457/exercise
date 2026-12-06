import streamlit as st
import pandas as pd
import json
import re
import time
from io import BytesIO
from PyPDF2 import PdfReader
from docx import Document
from pptx import Presentation
from openai import OpenAI, APIError, APITimeoutError

st.set_page_config(page_title="AI刷题工具", layout="wide")

# ========== 模型配置 ==========
PROVIDER_BASE_URL = "https://api.modelscope.cn/v1"
PRIMARY_MODEL = "Qwen2.5-7B-Instruct"
FALLBACK_ORDER = []
CLIENT_TIMEOUT = 90
MAX_RETRIES = 1
THINK_MODEL_MAX_TOKENS = 3000
VERIFY_CACHE_TTL_SEC = 30 * 60
_verify_cache = None
_verify_cache_expire = 0.0
ERROR_BANK_NAME = "❌ 错题本"
# ============================================================

def init_session():
    if "bank_list" not in st.session_state:
        st.session_state.bank_list = {ERROR_BANK_NAME: []}
    if ERROR_BANK_NAME not in st.session_state.bank_list:
        st.session_state.bank_list[ERROR_BANK_NAME] = []
    if "current_bank" not in st.session_state:
        st.session_state.current_bank = None
    if "answer_record" not in st.session_state:
        st.session_state.answer_record = {}
    if "error_set" not in st.session_state:
        st.session_state.error_set = set()
    if "current_q_idx" not in st.session_state:
        st.session_state.current_q_idx = 0

init_session()

TYPE_MAP = {
    "single": "单选题",
    "multiple": "多选题",
    "judge": "判断题",
    "fill": "填空题",
    "essay": "简答题"
}

def fetch_live_model_list(token: str) -> list[str]:
    global _verify_cache, _verify_cache_expire
    now = time.time()
    if _verify_cache is not None and now < _verify_cache_expire:
        return _verify_cache["model_ids"]
    import requests
    headers = {"Authorization": f"Bearer {token}"}
    resp = requests.get(f"{PROVIDER_BASE_URL}/models", headers=headers, timeout=CLIENT_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    live_ids = [m["id"] for m in data["data"]]
    _verify_cache = {"model_ids": live_ids}
    _verify_cache_expire = now + VERIFY_CACHE_TTL_SEC
    return live_ids

def resolve_effective_model(token: str) -> str:
    live_list = fetch_live_model_list(token)
    candidates = [PRIMARY_MODEL] + FALLBACK_ORDER
    for mid in candidates:
        if mid in live_list:
            return mid
    raise RuntimeError("主备模型都不在可用列表，无法推理")

def get_openai_client(token: str):
    return OpenAI(
        base_url=PROVIDER_BASE_URL,
        api_key=token,
        timeout=CLIENT_TIMEOUT,
        max_retries=MAX_RETRIES
    )

def chat_completion(messages: list[dict], token: str, is_reasoning_model: bool = False):
    effective_model_id = resolve_effective_model(token)
    max_tokens = THINK_MODEL_MAX_TOKENS if is_reasoning_model else 1024
    payload = {
        "model": effective_model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False
    }
    if is_reasoning_model:
        payload["reasoning_effort"] = "low"
    client = get_openai_client(token)
    try:
        resp = client.chat.completions.create(**payload)
        choice = resp.choices[0]
        if not choice.message.content and choice.finish_reason == "length":
            raise ValueError("max_tokens 不足，返回内容为空")
        return resp
    except APIError as e:
        status = getattr(e, "status_code", None)
        if status == 401:
            raise PermissionError("401 鉴权失败，核对魔搭Token") from e
        elif status == 404:
            raise RuntimeError("404 模型不存在") from e
        elif status == 429:
            raise RuntimeError("429 免费额度限流") from e
        elif status == 400 and "reasoning_effort" in payload:
            del payload["reasoning_effort"]
            return client.chat.completions.create(**payload)
        else:
            raise e
    except APITimeoutError:
        raise TimeoutError("请求超时，网络异常")

def read_text_from_file(uploaded_file):
    text = ""
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        for page in reader.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    elif name.endswith(".docx"):
        doc = Document(uploaded_file)
        for para in doc.paragraphs:
            text += para.text + "\n"
    elif name.endswith(".txt"):
        text = uploaded_file.read().decode("utf-8", errors="ignore")
    elif name.endswith(".pptx"):
        prs = Presentation(uploaded_file)
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text += shape.text + "\n"
    return text

def parse_question_json(raw):
    try:
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return []
        arr = json.loads(match.group())
        valid = []
        for q in arr:
            if "title" not in q:
                q["title"] = "题干缺失"
            q.setdefault("type", "essay")
            q.setdefault("options", "")
            q.setdefault("answer", "")
            q.setdefault("analysis", "")
            q.setdefault("category", "未分类")
            valid.append(q)
        return valid
    except Exception:
        return []

def import_table(file):
    name = file.name.lower()
    if name.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)
    df = df.fillna("")
    out = []
    for _, row in df.iterrows():
        out.append({
            "title": row.get("title", "题干缺失"),
            "type": row.get("type", "essay"),
            "options": row.get("options", ""),
            "answer": row.get("answer", ""),
            "analysis": row.get("analysis", ""),
            "category": row.get("category", "未分类")
        })
    return out

def export_excel(question_list):
    df = pd.DataFrame(question_list)
    buf = BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    buf.seek(0)
    return buf

def export_csv(question_list):
    df = pd.DataFrame(question_list)
    return df.to_csv(index=False, encoding="utf-8-sig")

def export_full_backup():
    backup = {
        "bank_list": st.session_state.bank_list,
        "answer_record": st.session_state.answer_record,
        "error_set": list(st.session_state.error_set)
    }
    return json.dumps(backup, ensure_ascii=False, indent=2)

def import_full_backup(json_str):
    data = json.loads(json_str)
    st.session_state.bank_list = data.get("bank_list", {ERROR_BANK_NAME: []})
    st.session_state.answer_record = data.get("answer_record", {})
    st.session_state.error_set = set(data.get("error_set", []))
    if ERROR_BANK_NAME not in st.session_state.bank_list:
        st.session_state.bank_list[ERROR_BANK_NAME] = []
    st.session_state.current_q_idx = 0

def get_category_stats(q_list):
    stat = {}
    for q in q_list:
        c = q["category"]
        stat[c] = stat.get(c, 0) + 1
    return stat

def get_type_stats(q_list):
    stat = {}
    for q in q_list:
        t = q["type"]
        stat[t] = stat.get(t, 0) + 1
    return stat

def add_to_error_bank(question):
    exists = any(q["title"] == question["title"] and q["answer"] == question["answer"]
                 for q in st.session_state.bank_list[ERROR_BANK_NAME])
    if not exists:
        st.session_state.bank_list[ERROR_BANK_NAME].append(question)

def remove_from_error_bank(question):
    st.session_state.bank_list[ERROR_BANK_NAME] = [
        q for q in st.session_state.bank_list[ERROR_BANK_NAME]
        if not (q["title"] == question["title"] and q["answer"] == question["answer"])
    ]

def render_answer_grid(q_list, bank_key):
    st.markdown("#### 📋 答题卡")
    cols = st.columns(15)
    for i, q in enumerate(q_list):
        rec_key = f"{bank_key}_{i}"
        status = "⬜"
        color = "background-color:#ffffff;"
        if rec_key in st.session_state.answer_record:
            if st.session_state.answer_record[rec_key]:
                status = "✅"
                color = "background-color:#d4edda;"
            else:
                status = "❌"
                color = "background-color:#f8d7da;"
        if i == st.session_state.current_q_idx:
            color += "border:2px solid #000;"
        with cols[i % 15]:
            if st.button(f"{i+1}{status}", key=f"grid_{bank_key}_{i}", help=f"跳转第{i+1}题"):
                st.session_state.current_q_idx = i
                st.rerun()

def render_single_question(q, idx, bank_key):
    rec_key = f"{bank_key}_{idx}"
    st.subheader(f"{idx+1}. {q['title']}")
    t = q["type"]
    opts = q["options"].split("||") if q["options"] else []
    user_ans = ""
    if t == "single":
        sel = st.radio("选项", opts, key=rec_key, index=None)
        user_ans = sel
    elif t == "multiple":
        sel = st.multiselect("选项", opts, key=rec_key)
        user_ans = "||".join(sel)
    elif t == "judge":
        sel = st.radio("判断", ["正确", "错误"], key=rec_key, index=None)
        user_ans = "true" if sel == "正确" else "false"
    elif t == "fill":
        user_ans = st.text_input("你的答案", key=rec_key)
    else:
        user_ans = st.text_area("简答作答", key=rec_key)

    col1, col2, col3, col4 = st.columns(4)
    submitted = rec_key in st.session_state.answer_record
    with col1:
        if st.button("提交核对", key=rec_key+"chk", disabled=submitted):
            if t in ("single", "multiple", "judge"):
                ok = user_ans == q["answer"]
                st.session_state.answer_record[rec_key] = ok
                if not ok:
                    st.session_state.error_set.add(rec_key)
                    add_to_error_bank(q)
                st.success("✅ 正确" if ok else "❌ 错误，已自动加入错题本")
            else:
                st.session_state.answer_record[rec_key] = None
                st.info("简答已标记提交，请自行对照解析")
            st.rerun()
    with col2:
        if st.button("手动标记错题", key=rec_key+"err"):
            st.session_state.error_set.add(rec_key)
            add_to_error_bank(q)
            st.warning("已加入错题本")
            st.rerun()
    with col3:
        if st.button("移出错题本", key=rec_key+"rm_err"):
            st.session_state.error_set.discard(rec_key)
            remove_from_error_bank(q)
            st.info("已移出错题本")
            st.rerun()
    with col4:
        if st.button("查看解析", key=rec_key+"exp"):
            st.write(f"参考答案：{q['answer']}")
            st.write(f"解析：{q['analysis']}")
    st.divider()

def render_nav_button(total_q):
    c1, c2 = st.columns(2)
    with c1:
        if st.button("← 上一题") and st.session_state.current_q_idx > 0:
            st.session_state.current_q_idx -= 1
            st.rerun()
    with c2:
        can_next = f"{st.session_state.current_bank}_{st.session_state.current_q_idx}" in st.session_state.answer_record
        if st.button("下一题 →", disabled=not can_next) and st.session_state.current_q_idx < total_q - 1:
            st.session_state.current_q_idx += 1
            st.rerun()

token = st.secrets.get("MODEL_SCOPE_TOKEN", "")

page = st.sidebar.radio("导航", [
    "📄 资料导入AI出题",
    "📊 外部题库/备份导入",
    "📚 按章节练习",
    "🔤 按题型练习",
    "⚙️ 题库管理 & 备份导出"
])

bank_names = list(st.session_state.bank_list.keys())
if bank_names:
    selected_bank = st.sidebar.selectbox("选择题库", bank_names, index=bank_names.index(st.session_state.current_bank) if st.session_state.current_bank in bank_names else 0)
    st.session_state.current_bank = selected_bank

if page == "📄 资料导入AI出题":
    st.header("AI生成题目")
    tab_text, tab_file = st.tabs(["📝 直接粘贴纯文本", "📁 上传文件（pdf/docx/pptx/txt）"])
    source_text = ""
    with tab_text:
        source_text = st.text_area("粘贴材料文字", height=300)
    with tab_file:
        uploaded = st.file_uploader("文件", type=["pdf", "docx", "pptx", "txt"])
        if uploaded:
            source_text = read_text_from_file(uploaded)
            st.success("文件读取完成")

    bank_name = st.text_input("新建题库名称", value="")
    num = st.slider("单次生成题量", 3, 20, 8)
    custom_prompt = st.text_area("补充出题要求",
        "提炼知识点，输出单选、多选、判断、填空、简答，输出严格JSON数组，字段title,type,options,answer,analysis,category")

    if source_text and bank_name and st.button("开始生成"):
        if not token:
            st.error("请到 Streamlit 后台 Secrets 添加 MODEL_SCOPE_TOKEN")
            st.stop()
        prompt = f"""参考材料：
{source_text}
任务：{custom_prompt}
一共生成 {num} 道题。
type只能是 single / multiple / judge / fill / essay。
选项多个用 || 分隔。
只返回JSON，不要多余文字。"""
        with st.spinner("调用模型出题中..."):
            try:
                resp = chat_completion([{"role": "user", "content": prompt}], token, is_reasoning_model=True)
                res = resp.choices[0].message.content
                questions = parse_question_json(res)
                st.write("生成预览：")
                st.json(questions)
                if st.button("确认入库"):
                    if bank_name not in st.session_state.bank_list:
                        st.session_state.bank_list[bank_name] = []
                    st.session_state.bank_list[bank_name].extend(questions)
                    st.success(f"已存入题库【{bank_name}】")
            except Exception as e:
                st.error(f"生成失败：{str(e)}")

elif page == "📊 外部题库/备份导入":
    st.header("导入")
    tab1, tab2 = st.tabs(["表格导入（CSV/Excel，追加题目）", "完整备份 JSON（恢复全部状态）"])
    with tab1:
        up = st.file_uploader("上传题库表格", type=["csv", "xlsx"])
        target_bank = st.selectbox("导入到哪个题库", bank_names + ["新建题库"])
        new_name = ""
        if target_bank == "新建题库":
            new_name = st.text_input("输入新题库名字")
        if up and st.button("导入表格"):
            qs = import_table(up)
            if qs:
                save_to = new_name if target_bank == "新建题库" else target_bank
                if save_to not in st.session_state.bank_list:
                    st.session_state.bank_list[save_to] = []
                st.session_state.bank_list[save_to].extend(qs)
                st.success(f"成功导入 {len(qs)} 题")
    with tab2:
        json_up = st.file_uploader("上传完整备份json", type=["json"])
        if json_up and st.button("导入完整备份（覆盖当前所有）"):
            content = json_up.read().decode("utf-8")
            import_full_backup(content)
            st.success("全部题库、进度、错题已恢复")
            st.rerun()

elif page == "📚 按章节练习":
    st.header("按章节练习")
    if not st.session_state.current_bank:
        st.info("先在侧边栏选择题库")
    else:
        q_all = st.session_state.bank_list[st.session_state.current_bank]
        if not q_all:
            st.info("该题库暂无题目")
        else:
            cat_stat = get_category_stats(q_all)
            items = list(cat_stat.items())
            sel_cat = st.selectbox("选择章节", [f"{k} ({v}题)" for k, v in items])
            cat_name = sel_cat.split(" (")[0]
            q_filtered = [x for x in q_all if x["category"] == cat_name]
            st.subheader(f"章节：{cat_name}，共 {len(q_filtered)} 题")
            render_answer_grid(q_filtered, st.session_state.current_bank)
            if st.session_state.current_q_idx < len(q_filtered):
                render_single_question(q_filtered[st.session_state.current_q_idx], st.session_state.current_q_idx, st.session_state.current_bank)
                render_nav_button(len(q_filtered))

elif page == "🔤 按题型练习":
    st.header("按题型练习")
    if not st.session_state.current_bank:
        st.info("先在侧边栏选择题库")
    else:
        q_all = st.session_state.bank_list[st.session_state.current_bank]
        if not q_all:
            st.info("该题库暂无题目")
        else:
            type_stat = get_type_stats(q_all)
            display = [f"{TYPE_MAP.get(k,k)} ({v}题)" for k, v in type_stat.items()]
            sel_disp = st.selectbox("选择题型", display)
            type_key = next(k for k, v in TYPE_MAP.items() if v in sel_disp)
            q_filtered = [x for x in q_all if x["type"] == type_key]
            st.subheader(f"{TYPE_MAP[type_key]}，共 {len(q_filtered)} 题")
            render_answer_grid(q_filtered, st.session_state.current_bank)
            if st.session_state.current_q_idx < len(q_filtered):
                render_single_question(q_filtered[st.session_state.current_q_idx], st.session_state.current_q_idx, st.session_state.current_bank)
                render_nav_button(len(q_filtered))

elif page == "⚙️ 题库管理 & 备份导出":
    st.header("题库管理、导出")
    if not st.session_state.current_bank:
        st.info("侧边栏选择题库")
    else:
        q_all = st.session_state.bank_list[st.session_state.current_bank]
        st.write(f"当前题库：{st.session_state.current_bank}，总量：{len(q_all)}")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            excel_buf = export_excel(q_all)
            st.download_button("📥 导出当前题库 Excel（外部刷题软件）", excel_buf, file_name="bank.xlsx")
        with col_b:
            csv_str = export_csv(q_all)
            st.download_button("📥 导出当前题库 CSV", csv_str, file_name="bank.csv")
        with col_c:
            full_json = export_full_backup()
            st.download_button("📥 导出【完整备份JSON】（多题库+进度+错题）", full_json, file_name="full_backup.json")
        st.divider()
        st.subheader("预览 & 删除题目")
        for idx, q in enumerate(q_all):
            st.write(f"{idx+1}. [{TYPE_MAP.get(q['type'],'未知')}] {q['title']}")
            if st.button(f"删除第 {idx+1} 题", key=f"del_{idx}"):
                q_all.pop(idx)
                st.rerun()
