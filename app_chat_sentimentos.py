# -*- coding: utf-8 -*-
"""
Aplicação Desktop de Análise de Sentimentos — Estilo Antigravity
Consome os modelos .pkl de:
  c:\\Users\\Desktop\\Documents\\Projeto-IA\\modelos
(serializados com joblib.dump a partir de portuguese_tweets_sentiment.ipynb)
Interface minimalista escura com:
  - Dropdown de seleção de modelo (e modo Comparar Todos) no topo
  - Caixa de prompt estilo Antigravity no centro/topo
  - Caixinha de resposta logo abaixo exibindo o sentimento (Positivo / Negativo)
"""

import html
import os
import pickle
import re
import sys
import threading
import unicodedata
import warnings

import customtkinter as ctk
import joblib
import spacy
from LeIA import SentimentIntensityAnalyzer

warnings.filterwarnings("ignore", category=UserWarning)


# ==============================================================================
# 1. CAMINHOS E MAPEAMENTO DOS MODELOS DE PROJETO-IA
# ==============================================================================
PASTA_PKL_PROJETO_IA = r"c:\Users\Desktop\Documents\Projeto-IA\modelos"

NOMES_AMIGAVEIS_PKL = {
    "tf_idf_linearsvc_tuned.pkl": "TF-IDF + LinearSVC (Tuned)",
    "tf_idf_reg_log_stica_tuned.pkl": "TF-IDF + Reg. Logística (Tuned)",
    "bow_1_2_reg_log_stica.pkl": "BoW (1,2) + Reg. Logística",
    "tf_idf_char_3_5_linearsvc.pkl": "TF-IDF Char (3,5) + LinearSVC",
    "tf_idf_complementnb_tuned.pkl": "TF-IDF + ComplementNB (Tuned)",
    "bow_1_2_naive_bayes.pkl": "BoW (1,2) + Naive Bayes",
    "tf_idf_naive_bayes_tuned.pkl": "TF-IDF + Naive Bayes (Tuned)",
}

ORDEM_PREFERENCIAL = [
    "TF-IDF + LinearSVC (Tuned)",
    "TF-IDF + Reg. Logística (Tuned)",
    "BoW (1,2) + Reg. Logística",
    "TF-IDF Char (3,5) + LinearSVC",
    "TF-IDF + ComplementNB (Tuned)",
    "BoW (1,2) + Naive Bayes",
    "TF-IDF + Naive Bayes (Tuned)",
]


def obter_diretorio_base() -> str:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


def obter_diretorio_executavel() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


# ==============================================================================
# 2. PRÉ-PROCESSAMENTO TEXTUAL (IDÊNTICO AO portuguese_tweets_sentiment.ipynb)
# ==============================================================================
STOPWORDS_MANTER = {
    # Advérbios de negação
    "não", "nao", "nem", "nunca", "jamais", "nada", "ninguém", "ninguem",
    "nenhum", "nenhuma", "tampouco", "sequer",
    # Intensificadores e atenuadores
    "muito", "muita", "muitos", "muitas", "mais", "menos", "demais",
    "bem", "mal", "tão", "tao", "tanto", "tanta", "tantos", "tantas",
    "pouco", "pouca", "poucos", "poucas", "bastante", "apenas", "só", "so",
    "somente", "quase", "totalmente", "completamente", "extremamente",
    "super", "mega", "hiper", "meio", "tudo", "todo", "toda", "todos", "todas",
    # Preposições de direção e relação
    "contra", "sem", "com", "sobre", "entre", "até", "ate", "para", "pra",
    "por", "desde", "após", "apos", "antes", "depois", "perante", "sob",
    # Conjunções adversativas e condicionais
    "mas", "porém", "porem", "contudo", "todavia", "entretanto", "embora",
    "apesar", "senão", "senao", "se", "caso", "salvo", "exceto", "ainda",
    "mesmo", "enquanto", "porque", "pois",
    # Pronomes interrogativos
    "quem", "qual", "quais", "quanto", "quanta", "quantos", "quantas",
    "onde", "como", "quando", "porquê", "quê", "que",
    # Pronomes pessoais e possessivos
    "eu", "tu", "ele", "ela", "nós", "nos", "vós", "vos", "eles", "elas",
    "você", "voce", "vocês", "voces", "me", "mim", "comigo", "te", "ti",
    "contigo", "si", "consigo", "lhe", "lhes",
    "meu", "minha", "meus", "minhas", "teu", "tua", "teus", "tuas",
    "seu", "sua", "seus", "suas", "nosso", "nossa", "nossos", "nossas",
    "vosso", "vossa", "vossos", "vossas",
}

RE_URLS = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
RE_MENCOES = re.compile(r"(?<!\w)@[A-Za-z0-9_]+")
RE_RT = re.compile(r"\brt\b\s*:?", re.IGNORECASE)
RE_EMOTICONS_LEAKAGE = re.compile(
    r"(?<!\w)("
    r"[:;=][\-o\*\']?[\)\]\(\[dDpP/\\:\}\{@\|3\*sS](?!\w)"
    r"|8[\-\']?[\)\(dDpP](?!\w)"
    r"|[\)\]\(\[dD][\-o\*\']?[:;=](?!\w)"
    r"|<\/?3(?!\w)"
    r"|x+d+(?!\w)"
    r"|\^[\._\-]?\^"
    r"|t[\._\-]t(?!\w)"
    r")"
)
RE_ALONGAMENTOS = re.compile(r"(.)\1{2,}", re.UNICODE)
RE_ESPACOS = re.compile(r"\s+")
RE_TEM_LETRA = re.compile(r"[a-zà-öø-ÿ]", re.IGNORECASE)


def is_emoji(texto: str) -> bool:
    return bool(texto) and any(unicodedata.category(ch) == "So" for ch in texto)


def limpar_texto_bruto(texto: str) -> str:
    if not isinstance(texto, str):
        return ""
    t = html.unescape(texto)
    t = unicodedata.normalize("NFKC", t)
    t = RE_URLS.sub(" ", t)
    t = RE_MENCOES.sub(" ", t)
    t = RE_RT.sub(" ", t)
    t = t.lower()
    t = RE_EMOTICONS_LEAKAGE.sub(" ", t)
    t = RE_ALONGAMENTOS.sub(r"\1\1", t)
    t = RE_ESPACOS.sub(" ", t).strip()
    return t


def limpeza_leve_leia(texto: str, remover_emoticons: bool = True) -> str:
    if not isinstance(texto, str):
        return ""
    t = html.unescape(texto)
    t = unicodedata.normalize("NFKC", t)
    t = RE_URLS.sub(" ", t)
    t = RE_MENCOES.sub(" ", t)
    t = RE_RT.sub(" ", t)
    if remover_emoticons:
        t = RE_EMOTICONS_LEAKAGE.sub(" ", t)
    return RE_ESPACOS.sub(" ", t).strip()


def processar_tokens(doc, stopwords_remover: set[str], usar_lema: bool = True) -> list[str]:
    tokens_limpos = []
    for token in doc:
        raw = token.text.strip()
        if not raw or token.is_space:
            continue
        if is_emoji(raw):
            tokens_limpos.append(raw)
            continue
        if token.is_punct or token.like_num:
            continue
        forma_base = token.lemma_ if usar_lema else token.text
        palavra = forma_base.lower().lstrip("#").strip()
        forma_orig = token.text.lower().lstrip("#").strip()
        if len(palavra) <= 1 or not RE_TEM_LETRA.search(palavra):
            continue
        if palavra in stopwords_remover or forma_orig in stopwords_remover:
            continue
        tokens_limpos.append(palavra)
    return tokens_limpos


def limpar_texto(
    texto: str,
    stopwords_remover: set[str],
    nlp_model,
    usar_lema: bool = True,
) -> str:
    if not isinstance(texto, str):
        return ""
    bruto_limpo = limpar_texto_bruto(texto)
    doc = nlp_model(bruto_limpo)
    return " ".join(processar_tokens(doc, stopwords_remover, usar_lema=usar_lema))


def carregar_modelo_spacy():
    desabilitar = ["parser", "ner"]
    try:
        import pt_core_news_sm
        nlp_model = pt_core_news_sm.load(disable=desabilitar)
    except Exception:
        base_dir = obter_diretorio_base()
        caminho_empacotado = os.path.join(base_dir, "pt_core_news_sm")
        if os.path.exists(caminho_empacotado):
            nlp_model = spacy.load(caminho_empacotado, disable=desabilitar)
        else:
            nlp_model = spacy.load("pt_core_news_sm", disable=desabilitar)

    stopwords_remover = {w.lower() for w in nlp_model.Defaults.stop_words} - STOPWORDS_MANTER
    return nlp_model, stopwords_remover


# ==============================================================================
# 3. GERENCIADOR DE MODELOS (PKLs de Projeto-IA\modelos + LeIA)
# ==============================================================================
OPCAO_COMPARAR_TODOS = "Comparar Todos os Modelos"
NOME_MODELO_LEIA = "LeIA (Análise de Léxico)"


class GerenciadorModelos:
    def __init__(self):
        self.nlp = None
        self.stopwords_remover: set[str] = set()
        self.sia = None
        self.pipelines: dict[str, object] = {}
        self.stopwords_custom: dict[str, set[str]] = {}
        self.ordem_modelos: list[str] = []
        self.pasta_origem_pkl: str = ""
        self.carregado = False
        self.erro_carregamento = None

    def carregar_tudo(self):
        try:
            self.nlp, self.stopwords_remover = carregar_modelo_spacy()
            self.sia = SentimentIntensityAnalyzer()

            # Prioriza os PKLs da pasta c:\Users\Desktop\Documents\Projeto-IA\modelos
            pastas_busca = [
                PASTA_PKL_PROJETO_IA,
                os.path.join(obter_diretorio_base(), "modelos_projeto_ia"),
                os.path.join(obter_diretorio_executavel(), "modelos"),
                obter_diretorio_base(),
                obter_diretorio_executavel(),
            ]

            arquivos_pkl = []
            for pasta in pastas_busca:
                if not os.path.isdir(pasta):
                    continue
                encontrados = [
                    os.path.join(pasta, arq)
                    for arq in sorted(os.listdir(pasta))
                    if arq.lower().endswith(".pkl")
                ]
                if encontrados:
                    self.pasta_origem_pkl = pasta
                    arquivos_pkl = encontrados
                    break

            for caminho in arquivos_pkl:
                nome_arq = os.path.basename(caminho)
                obj = None
                # Tenta joblib.load primeiro (formato de Projeto-IA\modelos) e fallback para pickle.load
                try:
                    obj = joblib.load(caminho)
                except Exception:
                    try:
                        with open(caminho, "rb") as f:
                            obj = pickle.load(f)
                    except Exception as exc:
                        print(f"Aviso: falha ao carregar {caminho}: {exc}")
                        continue

                if isinstance(obj, dict) and "pipeline" in obj:
                    nome = obj.get("nome", NOMES_AMIGAVEIS_PKL.get(nome_arq, nome_arq))
                    self.pipelines[nome] = obj["pipeline"]
                    if "stopwords" in obj:
                        self.stopwords_custom[nome] = obj["stopwords"]
                elif hasattr(obj, "predict"):
                    nome = NOMES_AMIGAVEIS_PKL.get(nome_arq, nome_arq)
                    self.pipelines[nome] = obj

            # Ordena conforme a ordem de referência
            for nome_pref in ORDEM_PREFERENCIAL:
                if nome_pref in self.pipelines:
                    self.ordem_modelos.append(nome_pref)
            for nome_extra in self.pipelines:
                if nome_extra not in self.ordem_modelos:
                    self.ordem_modelos.append(nome_extra)

            self.ordem_modelos.append(NOME_MODELO_LEIA)
            self.carregado = True
        except Exception as exc:
            self.erro_carregamento = str(exc)
            self.carregado = False

    def listar_opcoes_dropdown(self) -> list[str]:
        if not self.ordem_modelos:
            return [NOME_MODELO_LEIA]
        return [OPCAO_COMPARAR_TODOS] + self.ordem_modelos

    @staticmethod
    def _formatar_rotulo(predicao) -> str:
        val = str(predicao).strip().lower()
        if val in ("positivo", "pos", "1", "true", "positive"):
            return "Positivo"
        return "Negativo"

    def prever_modelo_unico(self, nome_modelo: str, texto: str) -> str:
        if nome_modelo == NOME_MODELO_LEIA:
            texto_leia = limpeza_leve_leia(texto, remover_emoticons=True)
            score = self.sia.polarity_scores(texto_leia)["compound"]
            return "Positivo" if score >= 0.0 else "Negativo"

        sw = self.stopwords_custom.get(nome_modelo, self.stopwords_remover)
        texto_limpo = limpar_texto(texto, stopwords_remover=sw, nlp_model=self.nlp, usar_lema=True)
        pred = self.pipelines[nome_modelo].predict([texto_limpo])[0]
        return self._formatar_rotulo(pred)

    def prever_todos(self, texto: str) -> list[tuple[str, str]]:
        resultados = []
        texto_limpo_padrao = limpar_texto(
            texto,
            stopwords_remover=self.stopwords_remover,
            nlp_model=self.nlp,
            usar_lema=True,
        )

        for nome in self.ordem_modelos:
            if nome == NOME_MODELO_LEIA:
                rotulo = self.prever_modelo_unico(NOME_MODELO_LEIA, texto)
                resultados.append((nome, rotulo))
                continue

            if nome in self.stopwords_custom:
                txt = limpar_texto(texto, stopwords_remover=self.stopwords_custom[nome], nlp_model=self.nlp, usar_lema=True)
            else:
                txt = texto_limpo_padrao

            pred = self.pipelines[nome].predict([txt])[0]
            resultados.append((nome, self._formatar_rotulo(pred)))

        return resultados


# ==============================================================================
# 4. INTERFACE ESTILO ANTIGRAVITY (DARK MINIMALISTA + CAIXINHA DE RESPOSTA)
# ==============================================================================
BG_WINDOW = "#0D0E11"
BG_SURFACE = "#15171C"
BG_SURFACE_INNER = "#1C1F26"
BORDER_SUBTLE = "#262932"
BORDER_FOCUS = "#3B82F6"
TEXT_PRIMARY = "#ECECEE"
TEXT_SECONDARY = "#8E929F"
TEXT_MUTED = "#5C606D"
ACCENT_BTN = "#2563EB"
ACCENT_BTN_HOVER = "#1D4ED8"

POS_BG = "#0D2818"
POS_BORDER = "#166534"
POS_TEXT = "#4ADE80"

NEG_BG = "#2A1215"
NEG_BORDER = "#7F1D1D"
NEG_TEXT = "#F87171"


class SentimentChatApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        ctk.set_appearance_mode("dark")
        self.configure(fg_color=BG_WINDOW)

        self.title("Antigravity • Análise de Sentimentos (Projeto-IA)")
        self.geometry("760x560")
        self.minsize(640, 460)

        self.gerenciador = GerenciadorModelos()
        self.ultimo_texto = ""

        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self._construir_topbar()
        self._construir_corpo_central()

        self._definir_estado_input(False)
        threading.Thread(target=self._inicializar_modelos_async, daemon=True).start()

    # --------------------------------------------------------------------------
    # Topo Minimalista (Dropdown do Modelo)
    # --------------------------------------------------------------------------
    def _construir_topbar(self):
        self.topbar = ctk.CTkFrame(
            self,
            fg_color=BG_WINDOW,
            corner_radius=0,
            height=56,
        )
        self.topbar.grid(row=0, column=0, sticky="ew", padx=28, pady=(16, 4))
        self.topbar.grid_columnconfigure(1, weight=1)

        marca_frame = ctk.CTkFrame(self.topbar, fg_color="transparent")
        marca_frame.grid(row=0, column=0, sticky="w")

        self.dot_status = ctk.CTkLabel(
            marca_frame,
            text="●",
            font=ctk.CTkFont(size=12),
            text_color="#F59E0B",
        )
        self.dot_status.pack(side="left", padx=(0, 6))

        self.lbl_marca = ctk.CTkLabel(
            marca_frame,
            text="Carregando modelos de Projeto-IA...",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            text_color=TEXT_SECONDARY,
        )
        self.lbl_marca.pack(side="left")

        seletor_frame = ctk.CTkFrame(
            self.topbar,
            fg_color=BG_SURFACE,
            border_width=1,
            border_color=BORDER_SUBTLE,
            corner_radius=10,
        )
        seletor_frame.grid(row=0, column=2, sticky="e")

        lbl_mod = ctk.CTkLabel(
            seletor_frame,
            text="Modelo",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=TEXT_SECONDARY,
        )
        lbl_mod.pack(side="left", padx=(12, 6), pady=5)

        self.var_modelo = ctk.StringVar(value="Carregando...")
        self.dropdown_modelos = ctk.CTkOptionMenu(
            seletor_frame,
            variable=self.var_modelo,
            values=["Carregando..."],
            width=260,
            height=30,
            corner_radius=7,
            fg_color=BG_SURFACE_INNER,
            button_color=BG_SURFACE_INNER,
            button_hover_color="#282C37",
            dropdown_fg_color=BG_SURFACE,
            dropdown_hover_color=BG_SURFACE_INNER,
            dropdown_text_color=TEXT_PRIMARY,
            text_color=TEXT_PRIMARY,
            font=ctk.CTkFont(family="Segoe UI", size=13),
            dropdown_font=ctk.CTkFont(family="Segoe UI", size=12),
            dynamic_resizing=False,
            command=self._ao_trocar_modelo,
        )
        self.dropdown_modelos.pack(side="left", padx=(0, 6), pady=5)

    # --------------------------------------------------------------------------
    # Corpo Central: Composer (Input) + Caixinha de Resposta Embaixo
    # --------------------------------------------------------------------------
    def _construir_corpo_central(self):
        self.main_container = ctk.CTkFrame(self, fg_color="transparent")
        self.main_container.grid(row=1, column=0, sticky="nsew", padx=28, pady=(8, 24))
        self.main_container.grid_columnconfigure(0, weight=1)
        self.main_container.grid_rowconfigure(1, weight=1)

        # 1. Card de Entrada (Composer estilo Antigravity)
        self.input_card = ctk.CTkFrame(
            self.main_container,
            fg_color=BG_SURFACE,
            border_width=1,
            border_color=BORDER_SUBTLE,
            corner_radius=14,
        )
        self.input_card.grid(row=0, column=0, sticky="ew", pady=(6, 16))
        self.input_card.grid_columnconfigure(0, weight=1)

        self.entry_mensagem = ctk.CTkEntry(
            self.input_card,
            placeholder_text="Digite uma mensagem para classificar o sentimento...",
            height=48,
            border_width=0,
            fg_color="transparent",
            text_color=TEXT_PRIMARY,
            placeholder_text_color=TEXT_MUTED,
            font=ctk.CTkFont(family="Segoe UI", size=15),
        )
        self.entry_mensagem.grid(row=0, column=0, padx=(16, 8), pady=(10, 4), sticky="ew")
        self.entry_mensagem.bind("<Return>", self._ao_enviar_evento)
        self.entry_mensagem.bind("<FocusIn>", lambda _: self.input_card.configure(border_color=BORDER_FOCUS))
        self.entry_mensagem.bind("<FocusOut>", lambda _: self.input_card.configure(border_color=BORDER_SUBTLE))

        input_footer = ctk.CTkFrame(self.input_card, fg_color="transparent")
        input_footer.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 10))
        input_footer.grid_columnconfigure(0, weight=1)

        lbl_dica = ctk.CTkLabel(
            input_footer,
            text="Pressione Enter para analisar • Troque o modelo acima para atualizar",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=TEXT_MUTED,
        )
        lbl_dica.grid(row=0, column=0, sticky="w", padx=4)

        self.btn_enviar = ctk.CTkButton(
            input_footer,
            text="Analisar  ↵",
            width=105,
            height=32,
            corner_radius=8,
            fg_color=ACCENT_BTN,
            hover_color=ACCENT_BTN_HOVER,
            text_color="#FFFFFF",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            command=self._analisar_mensagem,
        )
        self.btn_enviar.grid(row=0, column=1, sticky="e")

        # 2. Caixinha de Resposta Embaixo
        self.result_card = ctk.CTkFrame(
            self.main_container,
            fg_color=BG_SURFACE,
            border_width=1,
            border_color=BORDER_SUBTLE,
            corner_radius=14,
        )
        self.result_card.grid(row=1, column=0, sticky="nsew")
        self.result_card.grid_columnconfigure(0, weight=1)
        self.result_card.grid_rowconfigure(0, weight=1)

        self._mostrar_estado_vazio()

    # --------------------------------------------------------------------------
    # Estados da Caixinha de Resposta
    # --------------------------------------------------------------------------
    def _limpar_result_card(self):
        for widget in self.result_card.winfo_children():
            widget.destroy()

    def _mostrar_estado_vazio(self):
        self._limpar_result_card()
        self.result_card.configure(fg_color=BG_SURFACE, border_color=BORDER_SUBTLE)

        box = ctk.CTkFrame(self.result_card, fg_color="transparent")
        box.place(relx=0.5, rely=0.5, anchor="center")

        lbl = ctk.CTkLabel(
            box,
            text="O sentimento da mensagem aparecerá aqui",
            font=ctk.CTkFont(family="Segoe UI", size=14),
            text_color=TEXT_MUTED,
        )
        lbl.pack()

    def _mostrar_resultado_unico(self, nome_modelo: str, rotulo: str):
        self._limpar_result_card()
        eh_pos = rotulo == "Positivo"

        cor_fundo = POS_BG if eh_pos else NEG_BG
        cor_borda = POS_BORDER if eh_pos else NEG_BORDER
        cor_texto = POS_TEXT if eh_pos else NEG_TEXT

        self.result_card.configure(fg_color=cor_fundo, border_color=cor_borda)

        box = ctk.CTkFrame(self.result_card, fg_color="transparent")
        box.place(relx=0.5, rely=0.5, anchor="center")

        lbl_modelo = ctk.CTkLabel(
            box,
            text=nome_modelo.upper(),
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=TEXT_SECONDARY,
        )
        lbl_modelo.pack(pady=(0, 6))

        lbl_sentimento = ctk.CTkLabel(
            box,
            text=rotulo,
            font=ctk.CTkFont(family="Segoe UI", size=36, weight="bold"),
            text_color=cor_texto,
        )
        lbl_sentimento.pack()

    def _mostrar_resultado_comparacao(self, resultados: list[tuple[str, str]]):
        self._limpar_result_card()
        self.result_card.configure(fg_color=BG_SURFACE, border_color=BORDER_SUBTLE)

        wrapper = ctk.CTkScrollableFrame(
            self.result_card,
            fg_color="transparent",
            corner_radius=10,
        )
        wrapper.grid(row=0, column=0, sticky="nsew", padx=14, pady=12)
        wrapper.grid_columnconfigure(0, weight=1)
        wrapper.grid_columnconfigure(1, weight=1)

        for idx, (nome_mod, rotulo) in enumerate(resultados):
            eh_pos = rotulo == "Positivo"
            cor_borda = POS_BORDER if eh_pos else NEG_BORDER
            cor_texto = POS_TEXT if eh_pos else NEG_TEXT
            cor_badge = POS_BG if eh_pos else NEG_BG

            col = idx % 2
            row = idx // 2

            item = ctk.CTkFrame(
                wrapper,
                fg_color=BG_SURFACE_INNER,
                border_width=1,
                border_color=BORDER_SUBTLE,
                corner_radius=10,
            )
            item.grid(row=row, column=col, sticky="ew", padx=5, pady=5)
            item.grid_columnconfigure(0, weight=1)

            lbl_nome = ctk.CTkLabel(
                item,
                text=nome_mod,
                font=ctk.CTkFont(family="Segoe UI", size=13),
                text_color=TEXT_PRIMARY,
                anchor="w",
            )
            lbl_nome.grid(row=0, column=0, padx=(12, 8), pady=10, sticky="w")

            pill = ctk.CTkFrame(
                item,
                fg_color=cor_badge,
                border_width=1,
                border_color=cor_borda,
                corner_radius=6,
            )
            pill.grid(row=0, column=1, padx=(0, 10), pady=8, sticky="e")

            lbl_rot = ctk.CTkLabel(
                pill,
                text=rotulo,
                width=72,
                font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
                text_color=cor_texto,
            )
            lbl_rot.pack(padx=8, pady=2)

    # --------------------------------------------------------------------------
    # Lógica e Eventos
    # --------------------------------------------------------------------------
    def _inicializar_modelos_async(self):
        self.gerenciador.carregar_tudo()
        self.after(0, self._concluir_carregamento)

    def _concluir_carregamento(self):
        if not self.gerenciador.carregado:
            self.dot_status.configure(text_color="#EF4444")
            self.lbl_marca.configure(text=f"Erro: {self.gerenciador.erro_carregamento}")
            return

        self._definir_estado_input(True)
        opcoes = self.gerenciador.listar_opcoes_dropdown()
        modelo_padrao = opcoes[1] if len(opcoes) > 1 else opcoes[0]
        self.dropdown_modelos.configure(values=opcoes)
        self.dropdown_modelos.set(modelo_padrao)
        self.var_modelo.set(modelo_padrao)

        self.dot_status.configure(text_color="#22C55E")
        self.lbl_marca.configure(text=f"Antigravity Sentiment • {len(self.gerenciador.pipelines)} PKLs (Projeto-IA)")
        self.entry_mensagem.focus_set()

    def _definir_estado_input(self, habilitado: bool):
        estado = "normal" if habilitado else "disabled"
        self.entry_mensagem.configure(state=estado)
        self.btn_enviar.configure(state=estado)
        self.dropdown_modelos.configure(state=estado)

    def _ao_enviar_evento(self, _event):
        self._analisar_mensagem()

    def _ao_trocar_modelo(self, _novo_modelo: str):
        texto_atual = self.entry_mensagem.get().strip() or self.ultimo_texto
        if texto_atual and self.gerenciador.carregado:
            self._executar_classificacao(texto_atual)

    def _analisar_mensagem(self):
        texto = self.entry_mensagem.get().strip()
        if not texto or not self.gerenciador.carregado:
            return
        self.ultimo_texto = texto
        self._executar_classificacao(texto)

    def _executar_classificacao(self, texto: str):
        modelo_escolhido = self.var_modelo.get()
        if modelo_escolhido == OPCAO_COMPARAR_TODOS:
            resultados = self.gerenciador.prever_todos(texto)
            self._mostrar_resultado_comparacao(resultados)
        else:
            rotulo = self.gerenciador.prever_modelo_unico(modelo_escolhido, texto)
            self._mostrar_resultado_unico(modelo_escolhido, rotulo)


if __name__ == "__main__":
    app = SentimentChatApp()
    app.mainloop()
