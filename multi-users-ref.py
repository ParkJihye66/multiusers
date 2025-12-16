import os
import streamlit as st
import tempfile
import json
import uuid
from typing import Any, List, Dict, Optional
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from datetime import datetime
import logging
import re
import numpy as np

# 환경 변수 로드 (.env 파일 지원)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv가 없어도 환경 변수는 사용 가능

# Supabase 클라이언트
try:
    from supabase import create_client, Client
except ImportError:
    st.error("supabase 패키지가 설치되지 않았습니다. 'pip install supabase'를 실행하세요.")
    st.stop()

# 로깅 설정
log_dir = "logs"
if not os.path.exists(log_dir):
    os.makedirs(log_dir)

log_filename = os.path.join(log_dir, f"multi_users_{datetime.now().strftime('%Y%m%d')}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_filename, encoding='utf-8'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# HTTP 요청 로그 비활성화
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("langchain").setLevel(logging.WARNING)
logging.getLogger("langchain_openai").setLevel(logging.WARNING)

# 구분선 및 취소선 제거 함수
def remove_separators(text: str) -> str:
    """답변에서 구분선(---, ===, ___)과 취소선(~~텍스트~~)을 제거합니다."""
    if not text:
        return text
    text = re.sub(r'~~([^~]+)~~', r'\1', text)
    text = re.sub(r'\n\s*-{3,}\s*\n', '\n\n', text)
    text = re.sub(r'\n\s*={3,}\s*\n', '\n\n', text)
    text = re.sub(r'\n\s*_{3,}\s*\n', '\n\n', text)
    text = re.sub(r'^\s*-{3,}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*={3,}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\s*_{3,}\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

# Supabase 클라이언트 초기화 (Streamlit Secrets 지원)
@st.cache_resource
def init_supabase_client() -> Optional[Client]:
    """Supabase 클라이언트를 초기화합니다. Streamlit Secrets 지원."""
    try:
        # Streamlit Secrets에서 먼저 시도
        try:
            supabase_url = st.secrets.get("SUPABASE_URL") or os.getenv("SUPABASE_URL")
            supabase_key = (
                st.secrets.get("SUPABASE_SERVICE_ROLE_KEY") or 
                st.secrets.get("SUPABASE_ANON_KEY") or
                os.getenv("SUPABASE_SERVICE_ROLE_KEY") or 
                os.getenv("SUPABASE_ANON_KEY")
            )
        except:
            # Secrets가 없으면 환경 변수만 사용
            supabase_url = os.getenv("SUPABASE_URL")
            supabase_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY") or os.getenv("SUPABASE_ANON_KEY")
        
        if not supabase_url or not supabase_key:
            logger.warning("Supabase URL 또는 키가 설정되지 않았습니다.")
            return None
        
        return create_client(supabase_url, supabase_key)
    except Exception as e:
        logger.error(f"Supabase 클라이언트 초기화 실패: {e}")
        return None

# LLM 모델 선택 함수 (API 키를 세션 상태에서 가져옴)
def get_llm(model_name: str, temperature: float = 0.7) -> Any:
    """선택된 모델명에 따라 적절한 LLM 인스턴스를 반환합니다."""
    if model_name == "gpt-5.1":
        api_key = st.session_state.get("openai_api_key")
        if not api_key:
            st.error("OpenAI API 키를 입력해주세요.")
            st.stop()
        return ChatOpenAI(model="gpt-5.1", temperature=temperature, api_key=api_key)
    elif model_name == "claude-sonnet-4-5":
        from langchain_anthropic import ChatAnthropic
        api_key = st.session_state.get("anthropic_api_key")
        if not api_key:
            st.error("Anthropic API 키를 입력해주세요.")
            st.stop()
        return ChatAnthropic(model="claude-sonnet-4-5", temperature=temperature, api_key=api_key)
    elif model_name == "gemini-3-pro-preview":
        from langchain_google_genai import ChatGoogleGenerativeAI
        api_key = st.session_state.get("google_api_key")
        if not api_key:
            st.error("Google API 키를 입력해주세요.")
            st.stop()
        return ChatGoogleGenerativeAI(model="gemini-3-pro-preview", google_api_key=api_key, temperature=temperature)
    else:
        api_key = st.session_state.get("openai_api_key")
        if not api_key:
            st.error("OpenAI API 키를 입력해주세요.")
            st.stop()
        return ChatOpenAI(model="gpt-5.1", temperature=temperature, api_key=api_key)

# 페이지 설정
st.set_page_config(
    page_title="PDF 기반 멀티유저 멀티세션 RAG 챗봇",
    page_icon="📚",
    layout="wide"
)

# Supabase 클라이언트 초기화
supabase = init_supabase_client()

# 초기 상태 설정
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if "user_id" not in st.session_state:
    st.session_state.user_id = None

if "user_email" not in st.session_state:
    st.session_state.user_email = None

if "conversation_memory" not in st.session_state:
    st.session_state.conversation_memory = []

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "llm_model" not in st.session_state:
    st.session_state.llm_model = "gpt-5.1"

if "current_session_id" not in st.session_state:
    st.session_state.current_session_id = None

if "sessions_list" not in st.session_state:
    st.session_state.sessions_list = []

if "openai_api_key" not in st.session_state:
    st.session_state.openai_api_key = ""

if "anthropic_api_key" not in st.session_state:
    st.session_state.anthropic_api_key = ""

if "google_api_key" not in st.session_state:
    st.session_state.google_api_key = ""

if "embeddings" not in st.session_state:
    st.session_state.embeddings = None

# CSS 스타일 (ref.py 참고)
st.markdown("""
<style>
/* 헤딩 스타일 */
h1 {
    font-size: 1.4rem !important;
    font-weight: 600 !important;
    color: #ff69b4 !important;
}
h2 {
    font-size: 1.2rem !important;
    font-weight: 600 !important;
    color: #ffd700 !important;
}
h3 {
    font-size: 1.1rem !important;
    font-weight: 600 !important;
    color: #1f77b4 !important;
}
h4 {
    font-size: 1.1rem !important;
    font-weight: 600 !important;
}
h5 {
    font-size: 1rem !important;
    font-weight: 600 !important;
}
h6 {
    font-size: 0.95rem !important;
    font-weight: 600 !important;
}

/* 채팅 메시지 스타일 */
.stChatMessage {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
}

.stChatMessage p {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.5rem 0 !important;
}

.stChatMessage ul, .stChatMessage ol {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.5rem 0 !important;
}

.stChatMessage li {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.3rem 0 !important;
}

.stChatMessage strong, .stChatMessage b {
    font-size: 0.95rem !important;
    font-weight: 600 !important;
}

.stChatMessage blockquote {
    font-size: 0.95rem !important;
    line-height: 1.5 !important;
    margin: 0.5rem 0 !important;
    padding-left: 1rem !important;
    border-left: 3px solid #e0e0e0 !important;
}

.stChatMessage code {
    font-size: 0.9rem !important;
    background-color: #f5f5f5 !important;
    padding: 0.2rem 0.4rem !important;
    border-radius: 3px !important;
}

.stChatMessage * {
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}

.stButton > button {
    background-color: #ff69b4 !important;
    color: white !important;
    border: none !important;
    border-radius: 5px !important;
    padding: 0.5rem 1rem !important;
    font-weight: bold !important;
}

.stButton > button:hover {
    background-color: #ff1493 !important;
}
</style>
""", unsafe_allow_html=True)

# 제목
st.markdown("""
<div style="text-align: center; margin-bottom: 1rem;">
    <h1 style="font-size: 2.5rem; font-weight: bold; margin: 0; line-height: 1.2;">
        <span style="color: #1f77b4;">PDF 기반</span> 
        <span style="color: #ffd700;">멀티유저 멀티세션 RAG 챗봇</span>
    </h1>
</div>
""", unsafe_allow_html=True)

# 인증 함수들
def sign_up(email: str, password: str) -> bool:
    """회원가입"""
    if not supabase:
        st.error("Supabase 연결이 설정되지 않았습니다.")
        return False
    
    try:
        response = supabase.auth.sign_up({
            "email": email,
            "password": password
        })
        if response.user:
            return True
        return False
    except Exception as e:
        logger.error(f"회원가입 실패: {e}")
        st.error(f"회원가입 실패: {str(e)}")
        return False

def sign_in(email: str, password: str) -> bool:
    """로그인"""
    if not supabase:
        st.error("Supabase 연결이 설정되지 않았습니다.")
        return False
    
    try:
        response = supabase.auth.sign_in_with_password({
            "email": email,
            "password": password
        })
        if response.user:
            st.session_state.authenticated = True
            st.session_state.user_id = response.user.id
            st.session_state.user_email = response.user.email
            return True
        return False
    except Exception as e:
        logger.error(f"로그인 실패: {e}")
        st.error(f"로그인 실패: {str(e)}")
        return False

def sign_out():
    """로그아웃"""
    if supabase:
        try:
            supabase.auth.sign_out()
        except:
            pass
    st.session_state.authenticated = False
    st.session_state.user_id = None
    st.session_state.user_email = None
    st.session_state.chat_history = []
    st.session_state.processed_files = []
    st.session_state.vectorstore = None
    st.session_state.retriever = None
    st.session_state.current_session_id = None
    st.session_state.sessions_list = []

# Supabase 함수들 (사용자별)
def load_sessions_from_supabase(user_id: str) -> List[Dict]:
    """Supabase에서 사용자의 모든 세션을 로드합니다."""
    if not supabase:
        return []
    
    try:
        response = supabase.table("sessions").select("*").eq("user_id", user_id).order("updated_at", desc=True).execute()
        return response.data if response.data else []
    except Exception as e:
        logger.error(f"세션 로드 실패: {e}")
        return []

def save_session_to_supabase(user_id: str, session_name: str, chat_history: List, processed_files: List) -> Optional[str]:
    """세션을 Supabase에 저장합니다."""
    if not supabase:
        return None
    
    try:
        data = {
            "user_id": user_id,
            "session_name": session_name,
            "chat_history": chat_history,
            "processed_files": processed_files,
            "metadata": {}
        }
        response = supabase.table("sessions").insert(data).execute()
        if response.data:
            return response.data[0]["id"]
        return None
    except Exception as e:
        logger.error(f"세션 저장 실패: {e}")
        st.error(f"세션 저장 실패: {e}")
        return None

def update_session_in_supabase(session_id: str, chat_history: List, processed_files: List):
    """세션을 업데이트합니다."""
    if not supabase:
        return
    
    try:
        supabase.table("sessions").update({
            "chat_history": chat_history,
            "processed_files": processed_files
        }).eq("id", session_id).execute()
    except Exception as e:
        logger.error(f"세션 업데이트 실패: {e}")

def delete_session_from_supabase(session_id: str):
    """세션을 삭제합니다."""
    if not supabase:
        return
    
    try:
        supabase.table("sessions").delete().eq("id", session_id).execute()
    except Exception as e:
        logger.error(f"세션 삭제 실패: {e}")
        st.error(f"세션 삭제 실패: {e}")

def save_embeddings_to_supabase(session_id: str, documents: List[Document], file_name: str):
    """임베딩을 Supabase에 저장합니다."""
    if not supabase or not st.session_state.embeddings:
        return
    
    try:
        embeddings = st.session_state.embeddings
        embeddings_list = embeddings.embed_documents([doc.page_content for doc in documents])
        
        records = []
        for idx, (doc, embedding) in enumerate(zip(documents, embeddings_list)):
            records.append({
                "session_id": session_id,
                "file_name": file_name,
                "chunk_index": idx,
                "chunk_text": doc.page_content,
                "embedding": embedding,
                "metadata": doc.metadata
            })
        
        # 배치로 삽입
        batch_size = 100
        for i in range(0, len(records), batch_size):
            batch = records[i:i + batch_size]
            supabase.table("document_embeddings").insert(batch).execute()
        
        logger.info(f"임베딩 저장 완료: {file_name}, {len(records)}개 청크")
    except Exception as e:
        logger.error(f"임베딩 저장 실패: {e}")
        st.error(f"임베딩 저장 실패: {e}")

def load_embeddings_from_supabase(session_id: str) -> List[Document]:
    """Supabase에서 임베딩을 로드합니다."""
    if not supabase:
        return []
    
    try:
        response = supabase.table("document_embeddings").select("*").eq("session_id", session_id).order("chunk_index").execute()
        
        if not response.data:
            return []
        
        documents = []
        for row in response.data:
            doc = Document(
                page_content=row["chunk_text"],
                metadata={
                    **row.get("metadata", {}),
                    "source": row["file_name"],
                    "chunk_index": row["chunk_index"]
                }
            )
            documents.append(doc)
        
        return documents
    except Exception as e:
        logger.error(f"임베딩 로드 실패: {e}")
        return []

def search_similar_chunks(query: str, session_id: str, k: int = 10) -> List[Document]:
    """Supabase에서 유사한 청크를 검색합니다."""
    if not supabase or not st.session_state.embeddings:
        return []
    
    try:
        embeddings = st.session_state.embeddings
        query_embedding = embeddings.embed_query(query)
        
        # Supabase의 함수를 사용하여 검색
        try:
            response = supabase.rpc(
                "search_similar_chunks",
                {
                    "query_embedding": query_embedding,
                    "session_id_filter": session_id,
                    "match_threshold": 0.7,
                    "match_count": k
                }
            ).execute()
            
            if not response.data:
                return []
            
            documents = []
            for row in response.data:
                doc = Document(
                    page_content=row["chunk_text"],
                    metadata={
                        **row.get("metadata", {}),
                        "source": row["file_name"],
                        "chunk_index": row["chunk_index"],
                        "similarity": row["similarity"]
                    }
                )
                documents.append(doc)
            
            return documents
        except:
            # Fallback: 직접 검색
            all_docs = load_embeddings_from_supabase(session_id)
            if not all_docs:
                return []
            
            query_embedding = embeddings.embed_query(query)
            similarities = []
            for doc in all_docs:
                doc_embedding = embeddings.embed_query(doc.page_content)
                similarity = np.dot(query_embedding, doc_embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(doc_embedding)
                )
                similarities.append((similarity, doc))
            
            similarities.sort(reverse=True, key=lambda x: x[0])
            return [doc for _, doc in similarities[:k]]
    except Exception as e:
        logger.error(f"벡터 검색 실패: {e}")
        return []

def generate_session_title(first_question: str, first_answer: str, model_name: str) -> str:
    """첫 번째 질문과 답변을 기반으로 세션 제목을 생성합니다."""
    try:
        llm = get_llm(model_name, temperature=0.7)
        prompt = f"""다음은 사용자의 첫 번째 질문과 AI의 답변입니다.

질문: {first_question}

답변: {first_answer[:500]}

위 내용을 바탕으로 간결하고 명확한 세션 제목을 생성해주세요.
- 30자 이내로 작성
- 핵심 주제를 반영
- 제목만 작성하고 설명은 포함하지 마세요"""
        
        response = llm.invoke(prompt)
        title = response.content if hasattr(response, 'content') else str(response)
        title = title.strip().replace('"', '').replace("'", "")
        
        if len(title) > 30:
            title = title[:30]
        
        return title or f"세션 {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    except Exception as e:
        logger.error(f"세션 제목 생성 실패: {e}")
        return f"세션 {datetime.now().strftime('%Y-%m-%d %H:%M')}"

# 로그인 화면
if not st.session_state.authenticated:
    # Supabase 연결 확인
    if not supabase:
        st.error("⚠️ Supabase 연결이 설정되지 않았습니다.")
        st.markdown("""
        ### Supabase 설정 방법
        
        **로컬 실행 시:**
        1. `.env` 파일을 생성하고 다음을 추가하세요:
        ```
        SUPABASE_URL=your_supabase_url
        SUPABASE_ANON_KEY=your_anon_key
        ```
        
        **Streamlit Cloud 배포 시:**
        1. 앱 대시보드 → Settings → Secrets
        2. 다음 키를 추가하세요:
        ```
        SUPABASE_URL=your_supabase_url
        SUPABASE_ANON_KEY=your_anon_key
        ```
        
        Supabase 프로젝트는 [supabase.com](https://supabase.com)에서 생성할 수 있습니다.
        """)
        st.stop()
    
    st.markdown("### 로그인 또는 회원가입")
    
    tab1, tab2 = st.tabs(["로그인", "회원가입"])
    
    with tab1:
        login_email = st.text_input("이메일", key="login_email")
        login_password = st.text_input("비밀번호", type="password", key="login_password")
        
        if st.button("로그인", use_container_width=True):
            if login_email and login_password:
                if sign_in(login_email, login_password):
                    st.success("로그인 성공!")
                    st.rerun()
            else:
                st.warning("이메일과 비밀번호를 입력해주세요.")
    
    with tab2:
        signup_email = st.text_input("이메일", key="signup_email")
        signup_password = st.text_input("비밀번호", type="password", key="signup_password")
        signup_password_confirm = st.text_input("비밀번호 확인", type="password", key="signup_password_confirm")
        
        if st.button("회원가입", use_container_width=True):
            if signup_email and signup_password:
                if signup_password == signup_password_confirm:
                    if sign_up(signup_email, signup_password):
                        st.success("회원가입 성공! 로그인해주세요.")
                else:
                    st.warning("비밀번호가 일치하지 않습니다.")
            else:
                st.warning("이메일과 비밀번호를 입력해주세요.")
    
    st.stop()

# 로그인된 사용자만 접근 가능
# 세션 목록 로드
if supabase and st.session_state.user_id:
    st.session_state.sessions_list = load_sessions_from_supabase(st.session_state.user_id)

# Embeddings 초기화 (API 키가 있을 때만)
if st.session_state.openai_api_key and not st.session_state.embeddings:
    st.session_state.embeddings = OpenAIEmbeddings(api_key=st.session_state.openai_api_key)

# 사이드바 설정
with st.sidebar:
    st.markdown(f'<h3 style="color: #1f77b4;">로그인: {st.session_state.user_email}</h3>', unsafe_allow_html=True)
    
    if st.button("로그아웃", use_container_width=True):
        sign_out()
        st.rerun()
    
    st.markdown('<h2 style="color: #ff69b4;">0. API 키 설정</h2>', unsafe_allow_html=True)
    
    st.session_state.openai_api_key = st.text_input(
        "OpenAI API Key",
        value=st.session_state.openai_api_key,
        type="password",
        key="openai_key_input"
    )
    
    st.session_state.anthropic_api_key = st.text_input(
        "Anthropic API Key",
        value=st.session_state.anthropic_api_key,
        type="password",
        key="anthropic_key_input"
    )
    
    st.session_state.google_api_key = st.text_input(
        "Google API Key",
        value=st.session_state.google_api_key,
        type="password",
        key="google_key_input"
    )
    
    # API 키가 변경되면 embeddings 재초기화
    if st.session_state.openai_api_key and (
        not st.session_state.embeddings or 
        st.session_state.embeddings.openai_api_key != st.session_state.openai_api_key
    ):
        st.session_state.embeddings = OpenAIEmbeddings(api_key=st.session_state.openai_api_key)
    
    st.markdown('<h2 style="color: #1f77b4;">1. LLM 모델 선택</h2>', unsafe_allow_html=True)
    all_models = ["gpt-5.1", "gemini-3-pro-preview", "claude-sonnet-4-5"]
    
    if 'llm_model' not in st.session_state:
        st.session_state.llm_model = all_models[0]
    
    try:
        current_index = all_models.index(st.session_state.llm_model)
    except ValueError:
        current_index = 0
    
    selected_model = st.radio(
        "사용할 언어모델을 선택하세요",
        options=all_models,
        index=current_index,
        key='llm_model_radio'
    )
    st.session_state.llm_model = selected_model
    
    st.markdown('<h2 style="color: #ffd700;">2. 세션 관리</h2>', unsafe_allow_html=True)
    
    # 세션 선택
    session_options = ["새 세션"] + [s["session_name"] for s in st.session_state.sessions_list]
    selected_session_name = st.selectbox(
        "세션 선택",
        options=session_options,
        key="session_selector",
        index=0 if not st.session_state.current_session_id else next(
            (i + 1 for i, s in enumerate(st.session_state.sessions_list) if s["id"] == st.session_state.current_session_id),
            0
        )
    )
    
    # 세션 선택 시 자동 로드
    if "prev_selected_session" not in st.session_state:
        st.session_state.prev_selected_session = selected_session_name
    
    if selected_session_name != st.session_state.prev_selected_session:
        st.session_state.prev_selected_session = selected_session_name
        if selected_session_name != "새 세션":
            selected_session = next((s for s in st.session_state.sessions_list if s["session_name"] == selected_session_name), None)
            if selected_session:
                st.session_state.current_session_id = selected_session["id"]
                st.session_state.chat_history = selected_session.get("chat_history", [])
                st.session_state.processed_files = selected_session.get("processed_files", [])
                
                # Vector store 로드
                docs = load_embeddings_from_supabase(selected_session["id"])
                if docs and st.session_state.embeddings:
                    from langchain_community.vectorstores import FAISS
                    st.session_state.vectorstore = FAISS.from_documents(docs, st.session_state.embeddings)
                    st.session_state.retriever = st.session_state.vectorstore.as_retriever(
                        search_type="similarity",
                        search_kwargs={"k": 10}
                    )
                else:
                    st.session_state.vectorstore = None
                    st.session_state.retriever = None
                
                st.success(f"세션 '{selected_session_name}' 로드 완료")
                st.rerun()
        else:
            # 새 세션 선택 시 초기화
            st.session_state.current_session_id = None
            st.session_state.chat_history = []
            st.session_state.processed_files = []
            st.session_state.vectorstore = None
            st.session_state.retriever = None
            st.rerun()
    
    # 세션 로드 버튼
    if st.button("세션 로드", use_container_width=True):
        if selected_session_name != "새 세션":
            selected_session = next((s for s in st.session_state.sessions_list if s["session_name"] == selected_session_name), None)
            if selected_session:
                st.session_state.current_session_id = selected_session["id"]
                st.session_state.chat_history = selected_session.get("chat_history", [])
                st.session_state.processed_files = selected_session.get("processed_files", [])
                
                # Vector store 로드
                docs = load_embeddings_from_supabase(selected_session["id"])
                if docs and st.session_state.embeddings:
                    from langchain_community.vectorstores import FAISS
                    st.session_state.vectorstore = FAISS.from_documents(docs, st.session_state.embeddings)
                    st.session_state.retriever = st.session_state.vectorstore.as_retriever(
                        search_type="similarity",
                        search_kwargs={"k": 10}
                    )
                
                st.success(f"세션 '{selected_session_name}' 로드 완료")
                st.rerun()
    
    # 세션 저장 버튼
    if st.button("세션 저장", use_container_width=True):
        if len(st.session_state.chat_history) >= 2:
            first_question = st.session_state.chat_history[0].get("content", "")
            first_answer = st.session_state.chat_history[1].get("content", "")
            
            if first_question and first_answer:
                session_name = generate_session_title(first_question, first_answer, st.session_state.llm_model)
                session_id = save_session_to_supabase(
                    st.session_state.user_id,
                    session_name,
                    st.session_state.chat_history,
                    st.session_state.processed_files
                )
                
                if session_id:
                    if st.session_state.current_session_id:
                        update_session_in_supabase(
                            st.session_state.current_session_id,
                            st.session_state.chat_history,
                            st.session_state.processed_files
                        )
                    else:
                        st.session_state.current_session_id = session_id
                    
                    st.success(f"세션 '{session_name}' 저장 완료")
                    st.session_state.sessions_list = load_sessions_from_supabase(st.session_state.user_id)
                    st.rerun()
            else:
                st.warning("세션을 저장하려면 최소 1개의 질문과 답변이 필요합니다.")
        else:
            st.warning("세션을 저장하려면 최소 1개의 질문과 답변이 필요합니다.")
    
    # 세션 삭제 버튼
    if st.button("세션 삭제", use_container_width=True):
        if st.session_state.current_session_id:
            delete_session_from_supabase(st.session_state.current_session_id)
            st.session_state.current_session_id = None
            st.session_state.chat_history = []
            st.session_state.processed_files = []
            st.session_state.vectorstore = None
            st.session_state.retriever = None
            st.success("세션 삭제 완료")
            st.session_state.sessions_list = load_sessions_from_supabase(st.session_state.user_id)
            st.rerun()
        else:
            st.warning("삭제할 세션이 없습니다.")
    
    # 화면 초기화 버튼
    if st.button("화면 초기화", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.conversation_memory = []
        st.session_state.current_session_id = None
        st.rerun()
    
    # Vector DB 버튼
    if st.button("vectordb", use_container_width=True):
        if st.session_state.processed_files:
            st.markdown('<h3 style="color: #ffd700;">Vector DB 파일 목록</h3>', unsafe_allow_html=True)
            for file in st.session_state.processed_files:
                st.write(f"- {file}")
        else:
            st.info("Vector DB에 저장된 파일이 없습니다.")
    
    st.markdown('<h2 style="color: #ff69b4;">3. PDF 파일 업로드</h2>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader("PDF 파일을 선택하세요", type="pdf", accept_multiple_files=True)
    
    if uploaded_files:
        process_button = st.button("파일 처리하기")
        
        if process_button:
            if not st.session_state.embeddings:
                st.error("OpenAI API 키를 입력해주세요.")
            else:
                with st.spinner("PDF 파일을 처리 중입니다..."):
                    try:
                        temp_dir = tempfile.TemporaryDirectory()
                        all_docs = []
                        new_files = []
                        
                        for uploaded_file in uploaded_files:
                            if uploaded_file.name in st.session_state.processed_files:
                                continue
                            
                            temp_file_path = os.path.join(temp_dir.name, uploaded_file.name)
                            
                            with open(temp_file_path, "wb") as f:
                                f.write(uploaded_file.getbuffer())
                            
                            loader = PyPDFLoader(temp_file_path)
                            documents = loader.load()
                            
                            for doc in documents:
                                doc.metadata["source"] = uploaded_file.name
                            
                            all_docs.extend(documents)
                            new_files.append(uploaded_file.name)
                        
                        if not all_docs:
                            st.success("모든 파일이 이미 처리되었습니다.")
                        else:
                            text_splitter = RecursiveCharacterTextSplitter(
                                chunk_size=500,
                                chunk_overlap=100,
                                length_function=len
                            )
                            chunks = text_splitter.split_documents(all_docs)
                            
                            embeddings = st.session_state.embeddings
                            
                            if st.session_state.vectorstore is None:
                                from langchain_community.vectorstores import FAISS
                                vectorstore = FAISS.from_documents(chunks, embeddings)
                                st.session_state.vectorstore = vectorstore
                            else:
                                st.session_state.vectorstore.add_documents(chunks)
                            
                            st.session_state.retriever = st.session_state.vectorstore.as_retriever(
                                search_type="similarity",
                                search_kwargs={"k": 10}
                            )
                            
                            st.session_state.processed_files.extend(new_files)
                            
                            # Supabase에 임베딩 저장
                            for file_name in new_files:
                                file_docs = [doc for doc in chunks if doc.metadata.get("source") == file_name]
                                if file_docs and st.session_state.current_session_id:
                                    save_embeddings_to_supabase(
                                        st.session_state.current_session_id,
                                        file_docs,
                                        file_name
                                    )
                            
                            st.success(f"{len(new_files)}개 파일 처리 완료")
                    
                    except Exception as e:
                        st.error(f"파일 처리 중 오류: {str(e)}")
                        logger.error(f"PDF 파일 처리 오류: {e}")
    
    if st.session_state.processed_files:
        st.markdown('<h3 style="color: #ffd700;">처리된 파일 목록</h3>', unsafe_allow_html=True)
        for file in st.session_state.processed_files:
            st.write(f"- {file}")
    
    st.markdown('<h3 style="color: #1f77b4;">현재 설정</h3>', unsafe_allow_html=True)
    st.text(f"모델: {st.session_state.llm_model}")
    st.text(f"처리된 파일: {len(st.session_state.processed_files)}개")
    st.text(f"대화 기록: {len(st.session_state.chat_history)}개")
    if st.session_state.current_session_id:
        st.text(f"현재 세션: {st.session_state.current_session_id[:8]}...")

# 대화 내용 표시
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        if isinstance(message["content"], str):
            st.markdown(message["content"])
        else:
            st.write(message["content"])

# 사용자 입력 영역
if prompt := st.chat_input("질문을 입력하세요"):
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.write(prompt)
    
    # RAG 답변 생성
    if st.session_state.retriever is not None:
        with st.chat_message("assistant"):
            try:
                # Supabase에서 검색
                if st.session_state.current_session_id and supabase:
                    retrieved_docs = search_similar_chunks(prompt, st.session_state.current_session_id, k=10)
                else:
                    retrieved_docs = st.session_state.retriever.invoke(prompt)
                
                if not retrieved_docs:
                    response = f"'{prompt}'에 대한 관련 문서를 찾을 수 없습니다."
                else:
                    top_docs = retrieved_docs[:3]
                    context_text = ""
                    max_context_length = 8000
                    current_length = 0
                    
                    for i, doc in enumerate(top_docs):
                        doc_text = f"[문서 {i+1}]\n{doc.page_content}\n\n"
                        if current_length + len(doc_text) > max_context_length:
                            break
                        context_text += doc_text
                        current_length += len(doc_text)
                    
                    conversation_context = ""
                    if st.session_state.conversation_memory:
                        conversation_context = "\n\n=== 이전 대화 맥락 ===\n"
                        recent_conversations = st.session_state.conversation_memory[-50:]
                        for conv in recent_conversations:
                            conversation_context += f"{conv}\n"
                        conversation_context += "=== 대화 맥락 끝 ===\n"
                    
                    system_prompt = f"""
질문: {prompt}

관련 문서:
{context_text}{conversation_context}

위 문서 내용과 이전 대화 맥락을 모두 고려하여 질문에 답변해주세요.

답변 형식:
- 답변은 반드시 헤딩(# ## ###)을 사용하여 구조화하세요
- 주요 주제는 # (H1)로, 세부 내용은 ## (H2)로, 구체적 설명은 ### (H3)로 구분하세요
- 답변은 서술형으로 작성하되 존대말을 사용하세요
- 개조식이나 불완전한 문장을 사용하지 말고, 완전한 문장으로 서술하세요

주의사항:
- 답변 중간에 (문서1), (문서2) 같은 참조 표시를 하지 마세요
- "참조 문서:", "제공된 문서" 같은 문구를 사용하지 마세요
- 답변 중간에 구분선(---, ===, ___)을 사용하지 마세요
- 취소선(~~텍스트~~)을 사용하지 마세요
"""
                    
                    llm = get_llm(st.session_state.llm_model, temperature=1)
                    
                    response = ""
                    stream_placeholder = st.empty()
                    
                    # Stream mode로 답변 생성
                    for chunk in llm.stream(system_prompt):
                        if hasattr(chunk, 'content'):
                            chunk_text = chunk.content
                        else:
                            chunk_text = str(chunk)
                        response += chunk_text
                        cleaned_response = remove_separators(response)
                        stream_placeholder.markdown(cleaned_response)
                    
                    response = remove_separators(response)
                    
                    # 다음 질문 3개 생성
                    try:
                        next_questions_prompt = f"""
질문자가 한 질문: {prompt}

생성된 답변:
{response}

위 질문과 답변 내용을 검토하여, 질문자가 다음에 할 수 있는 중요한 3가지 질문을 생성해주세요.

요구사항:
- 답변 내용을 더 깊이 이해하기 위한 후속 질문
- 답변에서 언급된 내용을 구체화하거나 확장하는 질문
- 관련된 다른 주제나 관점을 탐색할 수 있는 질문
- 각 질문은 완전한 문장으로 작성하되, 간결하고 명확하게 작성
- 질문은 번호 없이 순서대로 나열하되, 각 질문은 별도의 줄에 작성

형식:
질문1
질문2
질문3

참고: 질문만 작성하고, 설명이나 추가 텍스트는 포함하지 마세요.
"""
                        next_questions_response = llm.invoke(next_questions_prompt)
                        next_questions_text = next_questions_response.content if hasattr(next_questions_response, 'content') else str(next_questions_response)
                        next_questions = [q.strip() for q in next_questions_text.strip().split('\n') if q.strip() and not q.strip().startswith('#')]
                        next_questions = next_questions[:3]
                        
                        if next_questions:
                            response += "\n\n"
                            response += "### 💡 다음에 물어볼 수 있는 질문들\n\n"
                            for i, question in enumerate(next_questions, 1):
                                response += f"{i}. {question}\n\n"
                            
                            stream_placeholder.markdown(response)
                    except Exception as e:
                        logger.warning(f"다음 질문 생성 실패: {e}")
                
                st.session_state.chat_history.append({"role": "assistant", "content": response})
                
                st.session_state.conversation_memory.append(f"사용자: {prompt}")
                st.session_state.conversation_memory.append(f"AI: {response}")
                if len(st.session_state.conversation_memory) > 100:
                    st.session_state.conversation_memory = st.session_state.conversation_memory[-100:]
                
                # 자동 저장
                if st.session_state.current_session_id:
                    update_session_in_supabase(
                        st.session_state.current_session_id,
                        st.session_state.chat_history,
                        st.session_state.processed_files
                    )
            
            except Exception as e:
                error_msg = f"오류가 발생했습니다: {str(e)}"
                st.error(error_msg)
                st.session_state.chat_history.append({"role": "assistant", "content": error_msg})
                logger.error(f"RAG 답변 생성 오류: {e}")
    else:
        with st.chat_message("assistant"):
            st.warning("RAG를 사용하려면 먼저 PDF 파일을 업로드하고 처리해주세요.")

