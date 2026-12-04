import streamlit as st
import json
import uuid
import re
from docx import Document
import requests

# ========== 魔搭 ModelScope 配置 ==========
API_KEY = st.secrets.get("MODELSCOPE_TOKEN", "")
BASE_URL = "https://api-inference.modelscope.cn/v1/chat/completions"
MODEL_NAME = "Qwen/Qwen3-8B-Instruct"

def call_llm(prompt: str) -> str:
    if not API_KEY:
        return "MODELSCOPE_TOKEN 未配置，请在 Secrets 中设置"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3
    }
    resp = requests.post(BASE_URL, headers=headers, json=payload, timeout=90)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]

def extract_text(file, file_type):
    text = ""
    if file_type == "pdf":
        import pdfplumber
        with pdfplumber.open(file) as pdf:
            for p in pdf.pages:
                t = p.extract_text()
                if t:
                    text += t + "\n"
    elif file_type == "docx":
        doc = Document(file)
        for para in doc.paragraphs:
            text += para.text + "\n"
    return text

def prompt_analyze_material(source_text):
    return f"""
阅读下面学习材料，评估知识点密度。
输出严格 JSON，不要多余文字。
字段：
"recommend_total": 推荐目标总题数（整数，范围 5～60）
"knowledge_points": 数组，里面是提炼出来的知识点名称，后续用作题目的 category。

规则：
- 内容少、知识点稀疏 → 5～12
- 中等篇幅、知识点适中 →13～30
- 内容量大、考点密集 →31～60
知识点名称简短，适合作为分类标签。

材料：
{source_text}
"""

def prompt_generate_batch(source_text, batch_size, knowledge_list, user_req):
    knowledge_hint = f"优先使用这些知识点作为分类：{knowledge_list}" if knowledge_list else ""
    default_rule = "优先抓取核心考点，多选题保证至少两个正确选项，填空题只挖关键名词，不出偏题怪题。"
    final_req = user_req.strip() if user_req.strip() else default_rule
    return f"""严格遵守下面全部规则，生成 {batch_size} 道题目。
{knowledge_hint}
额外出题要求：{final_req}
题型混合：单选 single、多选 multiple、填空 fill。
只输出纯 JSON，不要任何解释、前言、备注、markdown 标记，不要 ```。
字段定义：
type：single / multiple / fill
question：题干文字
options：数组，填空写 []
answer：单选为字符串；多选为字符串数组；填空为参考答案字符串
explain：解析，贴合原文
category：知识点/章节分类名称

示例：
[
  {{
    "qid":"xxx",
    "type":"single",
    "question":"xxx",
    "options":["A","B","C","D"],
    "answer":"A",
    "explain":"xxx",
    "category":"xxx"
  }}
]

材料原文：
{source_text}
"""

def prompt_review_question(raw_q):
    return f"""审核这道题目，判断是否合格。
输出 JSON，字段：
"status": "pass" / "fix" / "reject"
"fixed": 修正后的完整题目（status=fix 时填写，其余为空）
"reason": 简短原因。
校验点：答案有效、选项匹配、没有明显错误、不重复。
题目：
{raw_q}
"""

def init_state():
    if "quiz_banks" not in st.session_state:
        st.session_state["quiz_banks"] = {}
    if "selected_bank_id" not in st.session_state:
        st.session_state["selected_bank_id"] = None
    if "analysis_result" not in st.session_state:
        st.session_state["analysis_result"] = None

def judge_answer(q, user_ans):
    t = q["type"]
    ans = q["answer"]
    if t == "single":
        return user_ans and user_ans[0] == ans
    elif t == "multiple":
        return set(user_ans) == set(ans)
    elif t == "fill":
        user_str = "".join(user_ans).strip().lower()
        ref_str = ans.strip().lower()
        return ref_str in user_str
    return False

def get_q_color(q):
    if q.get("is_manual_wrong", False):
        return "#ffcccc"
    if "judged_correct" not in q:
        return "#ffffff"
    return "#ccffcc" if q["judged_correct"] else "#ffcccc"

init_state()
banks = st.session_state["quiz_banks"]

st.title("分批累积题库｜自动判题｜答题卡颜色标记")
tab_new, tab_manage, tab_do = st.tabs(["新建/追加题库", "题库管理", "刷题"])

# 新建追加
with tab_new:
    bank_mode = st.radio("模式", ["新建空题库", "选中已有题库追加题目"])
    bid = None
    if bank_mode == "新建空题库":
        bname = st.text_input("题库名称")
        if st.button("创建空题库") and bname.strip():
            new_bid = str(uuid.uuid4())
            banks[new_bid] = {
                "name": bname,
                "source_text": "",
                "target_total": 10,
                "knowledge_list": [],
                "questions": []
            }
            st.session_state["quiz_banks"] = banks
            st.success("创建成功")
            st.rerun()
    else:
        if banks:
            name_map = {bid: b["name"] for bid, b in banks.items()}
            sel_name = st.selectbox("选择题库", list(name_map.values()))
            bid = [k for k, v in name_map.items() if v == sel_name][0]
            st.session_state.selected_bank_id = bid
            st.info(f"当前题库：{banks[bid]['name']}，已有题目：{len(banks[bid]['questions'])}")
        else:
            st.warning("暂无题库，先新建")

    if bid:
        source_type = st.radio("资料类型", ["纯文本", "PDF", "Word(docx)"])
        text_content = ""
        if source_type == "纯文本":
            text_content = st.text_area("粘贴资料", height=250)
        else:
            f = st.file_uploader("上传文件", type=["pdf", "docx"])
            if f:
                ext = f.name.split(".")[-1].lower()
                text_content = extract_text(f, ext)
                st.success("文本提取完成")
                with st.expander("预览"):
                    st.write(text_content[:2000])
        if st.button("📊 分析资料，估算目标总题量") and text_content.strip():
            with st.spinner("分析知识点密度"):
                res_raw = call_llm(prompt_analyze_material(text_content))
            try:
                st.session_state.analysis_result = json.loads(res_raw)
                banks[bid]["source_text"] = text_content
                banks[bid]["knowledge_list"] = st.session_state.analysis_result["knowledge_points"]
                banks[bid]["target_total"] = st.session_state.analysis_result["recommend_total"]
                st.session_state["quiz_banks"] = banks
                st.success("分析完成")
            except Exception as e:
                st.error(f"解析失败：{e}")
        ar = st.session_state.analysis_result or {"recommend_total": 10, "knowledge_points": []}
        target_total = st.number_input("目标总题数", min_value=5, max_value=60, value=banks[bid].get("target_total", 10))
        batch_size = st.number_input("每批生成数量（推荐 5～8）", min_value=1, max_value=10, value=5)
        user_req = st.text_area("自定义出题要求（留空使用默认）", height=120)
        if st.button("生成下一批并自动核查入库"):
            src = banks[bid]["source_text"]
            kl = banks[bid]["knowledge_list"]
            if not src.strip():
                st.warning("请先提供资料并分析")
            else:
                with st.spinner("生成一批题目"):
                    batch_raw = call_llm(prompt_generate_batch(src, batch_size, kl, user_req))
                try:
                    batch = json.loads(batch_raw)
                    added = 0
                    for q in batch:
                        q["qid"] = str(uuid.uuid4())
                        review_raw = call_llm(prompt_review_question(q))
                        rev = json.loads(review_raw)
                        if rev["status"] == "pass":
                            q["is_manual_wrong"] = False
                            banks[bid]["questions"].append(q)
                            added += 1
                        elif rev["status"] == "fix":
                            fixed_q = rev["fixed"]
                            fixed_q["qid"] = str(uuid.uuid4())
                            fixed_q["is_manual_wrong"] = False
                            banks[bid]["questions"].append(fixed_q)
                            added += 1
                    st.session_state["quiz_banks"] = banks
                    st.success(f"本轮入库 {added} 题，当前总数：{len(banks[bid]['questions'])} / {target_total}")
                except Exception as e:
                    st.error(f"本轮生成/校验出错：{e}")

# 题库管理
with tab_manage:
    if not banks:
        st.info("暂无题库")
    else:
        name_map = {bid: b["name"] for bid, b in banks.items()}
        sel_name = st.selectbox("选择要管理的题库", list(name_map.values()))
        bid = [k for k, v in name_map.items() if v == sel_name][0]
        bk = banks[bid]
        st.subheader(f"{bk['name']} ｜ 共 {len(bk['questions'])} 题")
        for idx, q in enumerate(bk["questions"]):
            c = get_q_color(q)
            with st.container():
                st.markdown(f"<div style='background:{c};padding:10px;border-radius:8px'>", unsafe_allow_html=True)
                st.write(f"【{q['type']}】【{q['category']}】 {q['question']}")
                st.write(f"答案：{q['answer']}")
                col1, col2 = st.columns(2)
                if col1.button("手动标记错题", key=f"mw_{bid}_{q['qid']}"):
                    q["is_manual_wrong"] = not q.get("is_manual_wrong", False)
                    st.session_state["quiz_banks"] = banks
                    st.rerun()
                if col2.button("删除该题", key=f"del_{bid}_{q['qid']}"):
                    bk["questions"].pop(idx)
                    st.session_state["quiz_banks"] = banks
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)
        # CSV 导出
        csv_text = "type,category,question,options,answer,explain\n"
        for q in bk["questions"]:
            opt_str = "|".join(q["options"])
            ans_str = "|".join(q["answer"]) if isinstance(q["answer"], list) else q["answer"]
            line = f"{q['type']},{q['category']},{q['question']},{opt_str},{ans_str},{q['explain']}\n"
            csv_text += line
        st.download_button("导出 CSV（给其他刷题软件）", csv_text, file_name="quiz.csv", mime="text/csv")
        # 备份 JSON
        json_str = json.dumps(bk, ensure_ascii=False, indent=2)
        st.download_button("导出 JSON 备份", json_str, file_name="bank_backup.json", mime="application/json")

# 刷题
with tab_do:
    if not banks:
        st.info("暂无题库")
    else:
        name_map = {bid: b["name"] for bid, b in banks.items()}
        sel_name = st.selectbox("选择刷题题库", list(name_map.values()))
        bid = [k for k, v in name_map.items() if v == sel_name][0]
        bk = banks[bid]
        qs = bk["questions"]
        if not qs:
            st.warning("题库还没有题目")
        else:
            cats = sorted({q["category"] for q in qs})
            filter_cat = st.selectbox("筛选知识点分类", ["全部"] + cats)
            filter_type = st.selectbox("筛选题型", ["全部", "single", "multiple", "fill"])
            filter_wrong = st.checkbox("只看标记错题")
            show = []
            for q in qs:
                ok = True
                if filter_cat != "全部" and q["category"] != filter_cat:
                    ok = False
                if filter_type != "全部" and q["type"] != filter_type:
                    ok = False
                if filter_wrong and not q.get("is_manual_wrong", False):
                    ok = False
                if ok:
                    show.append(q)
            if not show:
                st.info("筛选后无题目")
            else:
                qid_list = [x["qid"] for x in show]
                cur_idx = st.slider("题号", 0, len(show)-1, 0)
                q = show[cur_idx]
                st.markdown(f"<div style='background:{get_q_color(q)};padding:12px;border-radius:8px'>", unsafe_allow_html=True)
                st.write(f"【{q['type']}】【{q['category']}】 {q['question']}")
                user_ans = []
                if q["type"] == "single":
                    sel = st.radio("选项", q["options"], key=f"ans_{q['qid']}")
                    user_ans = [sel]
                elif q["type"] == "multiple":
                    sel = st.multiselect("多选", q["options"], key=f"ans_{q['qid']}")
                    user_ans = sel
                elif q["type"] == "fill":
                    txt = st.text_input("填空作答", key=f"ans_{q['qid']}")
                    user_ans = [txt]
                if st.button("提交答案判题"):
                    ok = judge_answer(q, user_ans)
                    q["judged_correct"] = ok
                    st.session_state["quiz_banks"] = banks
                    st.success("答对 ✅" if ok else "答错 ❌")
                if st.button("切换手动错题标记", key=f"sw_{q['qid']}"):
                    q["is_manual_wrong"] = not q.get("is_manual_wrong", False)
                    st.session_state["quiz_banks"] = banks
                    st.rerun()
                if st.checkbox("查看解析", key=f"exp_{q['qid']}"):
                    st.write(f"解析：{q['explain']}")
                st.markdown("</div>", unsafe_allow_html=True)
