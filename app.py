import re
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Quran EDA Dashboard",
    page_icon="🕌",
    layout="wide",
)

# ----------------------------------------------------------------------------
# THEME (Islamic green)
# ----------------------------------------------------------------------------
st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=Amiri:wght@400;700&family=Amiri+Quran&display=swap" rel="stylesheet">
    <style>
    .stApp {
        background-color: #07211a;
        color: #e6f2ea;
    }
    section[data-testid="stSidebar"] {
        background-color: #051510;
    }
    section[data-testid="stSidebar"] * {
        color: #e6f2ea !important;
    }
    h1, h2, h3 {
        color: #d4af37;
    }
    p, span, label, .stMarkdown, .stCaption {
        color: #e6f2ea;
    }
    .hero {
        background: linear-gradient(135deg, #051510 0%, #0b3d2e 50%, #14532d 100%);
        padding: 2.5rem 2rem;
        border-radius: 14px;
        text-align: center;
        margin-bottom: 2rem;
        border: 1px solid #d4af37;
    }
    .hero-ayah {
        font-family: "Amiri Quran", "Amiri", "Traditional Arabic", "Scheherazade New", serif;
        font-size: 2.1rem;
        color: #f4e9c9;
        line-height: 2.6;
        direction: rtl;
    }
    .hero-translation {
        font-size: 1rem;
        color: #cfe3d7;
        margin-top: 1rem;
        font-style: italic;
    }
    .hero-ref {
        font-size: 0.85rem;
        color: #d4af37;
        margin-top: 0.5rem;
        letter-spacing: 1px;
    }
    div[data-testid="stMetric"] {
        background-color: #0e2f24;
        border: 1px solid #1c6b45;
        border-radius: 10px;
        padding: 0.8rem;
    }
    div[data-testid="stMetric"] label {
        color: #cfe3d7 !important;
    }
    div[data-testid="stMetricValue"] {
        color: #f4e9c9 !important;
    }
    div[data-testid="stExpander"] {
        background-color: #0e2f24;
        border: 1px solid #1c6b45;
        border-radius: 8px;
    }
    .stDataFrame {
        background-color: #0e2f24;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# HERO SECTION
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-ayah">
        قُلۡ لَّوۡ كَانَ ٱلۡبَحۡرُ مِدَادًا لِّكَلِمَـٰتِ رَبِّی لَنَفِدَ ٱلۡبَحۡرُ قَبۡلَ أَن تَنفَدَ كَلِمَـٰتُ رَبِّی وَلَوۡ جِئۡنَا بِمِثۡلِهِۦ مَدَدًا
        </div>
        <div class="hero-translation">
        "Say, 'If the ocean were ink for [writing] the words of my Lord, the ocean would be exhausted before the words of my Lord were exhausted, even if We brought the like of it as a supplement.'"
        </div>
        <div class="hero-ref">Surah Al-Kahf (18:109)</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.title("📖 Exploratory Data Analysis of the Noble Quran")
st.caption("A verse-level statistical exploration of the Quran dataset — Meccan vs Medinan patterns, surah lengths, and word usage.")

sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#222222",
    "text.color": "#222222",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "grid.color": "#dddddd",
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#cccccc",
    "legend.labelcolor": "#222222",
})

# ----------------------------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("The Quran Dataset.csv")

    # fix last ayah's word list/count (as in the notebook)
    df.loc[df['ayah_no_quran'] == 6236, 'list_of_words'] = '[مِنَ,ٱلْجِنَّةِ,وَٱلنَّاسِ]'
    df.loc[df['ayah_no_quran'] == 6236, 'no_of_word_ayah'] = 3

    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "Could not find **'The Quran Dataset.csv'**. "
        "Place the CSV file in the same folder as this app and rerun."
    )
    st.stop()

# ----------------------------------------------------------------------------
# BUILD SURAH SUMMARY (same as notebook)
# ----------------------------------------------------------------------------
surah_summary = (
    df.groupby(['surah_no', 'surah_name_en', 'place_of_revelation'])
    .agg(total_ayah_surah=('total_ayah_surah', 'first'),
         total_words=('no_of_word_ayah', 'sum'))
    .reset_index()
)
surah_summary['avg_words_per_ayah'] = surah_summary['total_words'] / surah_summary['total_ayah_surah']

sajdah = df[df["sajah_ayah"]]

# ----------------------------------------------------------------------------
# "O BELIEVERS" vs "O PEOPLE" PHRASE ANALYSIS
# ----------------------------------------------------------------------------
new_df = df.copy()
arabic_diacritics = re.compile(r'[\u064B-\u065F\u0670\u06D6-\u06ED]')

def strip_diacritics(text):
    return arabic_diacritics.sub('', text)

new_df['ayah_ar_no_tashkeel'] = new_df['ayah_ar'].apply(strip_diacritics)

phrase_believers = "يأيها ٱلذين ءامنوا"
phrase_people = "يأيها ٱلناس"

new_df['has_believers'] = new_df['ayah_ar_no_tashkeel'].str.contains(phrase_believers, na=False)
new_df['has_people'] = new_df['ayah_ar_no_tashkeel'].str.contains(phrase_people, na=False)

phrase_summary = new_df.groupby('place_of_revelation')[['has_believers', 'has_people']].sum()

# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
st.sidebar.header("🕌 About this Dashboard")
st.sidebar.markdown(
    """
    This dashboard explores the **6,236 verses (ayat)** of the Noble Quran,
    comparing structural and linguistic patterns between
    **Meccan** and **Medinan** revelations.
    """
)
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Total Ayahs:** {len(df)}")
st.sidebar.markdown(f"**Total Surahs:** {df['surah_no'].nunique()}")
st.sidebar.markdown(f"**Sajdah Ayahs:** {sajdah.shape[0]}")

# ----------------------------------------------------------------------------
# KEY METRICS
# ----------------------------------------------------------------------------
st.markdown("## 📊 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Ayahs", f"{len(df):,}")
col2.metric("Total Surahs", df['surah_no'].nunique())
col3.metric("Meccan Surahs", (surah_summary['place_of_revelation'] == 'Meccan').sum())
col4.metric("Medinan Surahs", (surah_summary['place_of_revelation'] == 'Medinan').sum())

with st.expander("Preview raw data"):
    st.dataframe(df.head(10))

with st.expander("Missing values check"):
    st.dataframe(df.isna().sum().rename("missing_count"))
    st.caption("Only `sajdah_no` has missing values — expected, since only 15 ayahs in the Quran are Sajdah verses.")

with st.expander("Sajdah ayahs (15 total)"):
    st.dataframe(sajdah[['surah_name_en', 'ayah_no_surah', 'ayah_no_quran']])

st.markdown("---")

# ----------------------------------------------------------------------------
# SURAH-LEVEL: MECCAN VS MEDINAN COUNTS
# ----------------------------------------------------------------------------
st.markdown("## 🕋 Meccan vs Medinan: Surahs & Ayahs")

c1, c2 = st.columns(2)

with c1:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(data=surah_summary, x='place_of_revelation', palette=['#1c6b45', '#d4af37'], ax=ax)
    ax.set_title('Number of Surahs: Meccan vs Medinan')
    ax.set_xlabel("")
    st.pyplot(fig)

with c2:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(data=df, x='place_of_revelation', palette=['#1c6b45', '#d4af37'], ax=ax)
    ax.set_title('Number of Ayat: Meccan vs Medinan')
    ax.set_xlabel("")
    st.pyplot(fig)

st.dataframe(
    surah_summary.groupby('place_of_revelation')['total_ayah_surah']
    .agg(['count', 'sum', 'mean'])
    .rename(columns={'count': 'num_surahs', 'sum': 'total_ayahs', 'mean': 'avg_ayahs_per_surah'})
)

st.markdown("---")

# ----------------------------------------------------------------------------
# WORD COUNT ANALYSIS
# ----------------------------------------------------------------------------
st.markdown("## 🧮 Word Count: Meccan vs Medinan")

c1, c2 = st.columns(2)

with c1:
    mean_words = surah_summary.groupby('place_of_revelation', as_index=False)['total_words'].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=mean_words, x='place_of_revelation', y='total_words', palette=['#1c6b45', '#d4af37'], ax=ax)
    ax.set_title('Average Number of Words per Surah')
    ax.set_xlabel('Place of Revelation')
    ax.set_ylabel('Average Words')
    st.pyplot(fig)

with c2:
    mean_avg_words = surah_summary.groupby('place_of_revelation', as_index=False)['avg_words_per_ayah'].mean()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=mean_avg_words, x='place_of_revelation', y='avg_words_per_ayah', palette=['#1c6b45', '#d4af37'], ax=ax)
    ax.set_title('Average Number of Words per Ayah')
    ax.set_xlabel('Place of Revelation')
    ax.set_ylabel('Average Words')
    st.pyplot(fig)

fig, ax = plt.subplots(figsize=(7, 5))
sns.boxplot(data=surah_summary, x='place_of_revelation', y='avg_words_per_ayah', palette=['#1c6b45', '#d4af37'], ax=ax)
sns.stripplot(data=surah_summary, x='place_of_revelation', y='avg_words_per_ayah', color='black', alpha=0.4, size=3, ax=ax)
ax.set_title('Average Words per Ayah: Meccan vs Medinan Surahs')
ax.set_ylabel('Avg words per ayah')
st.pyplot(fig)

st.dataframe(surah_summary.groupby('place_of_revelation')['avg_words_per_ayah'].agg(['mean', 'median', 'std']))

st.markdown(
    "**Insight:** Medinan ayahs average roughly **double the word count** of Meccan ayahs — "
    "consistent with Medinan revelation covering legal and social matters requiring more detail, "
    "while Meccan revelation favored short, rhythmic verses centered on belief and monotheism."
)

with st.expander("Medinan surahs with low avg words/ayah (< 10)"):
    st.dataframe(
        surah_summary[
            (surah_summary['place_of_revelation'] == 'Medinan') & (surah_summary['avg_words_per_ayah'] < 10)
        ]
    )

st.markdown("---")

# ----------------------------------------------------------------------------
# TOP 10 SURAHS
# ----------------------------------------------------------------------------
st.markdown("## 📝 Top 10 Surahs")

c1, c2 = st.columns(2)

with c1:
    top10_ayah = surah_summary.sort_values('total_ayah_surah', ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(data=top10_ayah, x='surah_name_en', y='total_ayah_surah', hue='place_of_revelation', hue_order=['Meccan', 'Medinan'],
                palette=['#1c6b45', '#d4af37'], dodge=False, ax=ax)
    ax.set_title('Top 10 Surahs by Number of Ayahs')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    st.pyplot(fig)

with c2:
    top10_words = surah_summary.sort_values('total_words', ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.barplot(data=top10_words, x='surah_name_en', y='total_words', hue='place_of_revelation', hue_order=['Meccan', 'Medinan'],
                palette=['#1c6b45', '#d4af37'], dodge=False, ax=ax)
    ax.set_title('Top 10 Surahs by Total Word Count')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    st.pyplot(fig)

st.markdown("---")

# ----------------------------------------------------------------------------
# SURAH LENGTH DISTRIBUTION / SCATTER
# ----------------------------------------------------------------------------
st.markdown("## 📏 Surah Length Patterns")

c1, c2 = st.columns(2)

with c1:
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=surah_summary, x='total_ayah_surah', y='total_words',
                     hue='place_of_revelation', palette=['#1c6b45', '#d4af37'], s=60, ax=ax)
    ax.set_title('Surah Length: Ayah Count vs Word Count')
    ax.set_xlabel('Number of ayahs')
    ax.set_ylabel('Total words')
    st.pyplot(fig)

with c2:
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.histplot(surah_summary['total_ayah_surah'], bins=30, kde=True, color='#1c6b45', ax=ax)
    ax.set_title('Distribution of Surah Lengths (Ayah count)')
    ax.set_xlabel('Number of Ayat')
    st.pyplot(fig)

m1, m2 = st.columns(2)
m1.metric("Median surah length", f"{surah_summary['total_ayah_surah'].median():.0f} ayat")
m2.metric("Surahs with < 20 ayat", f"{(surah_summary['total_ayah_surah'] < 20).sum()} / 114")

st.markdown("---")

# ----------------------------------------------------------------------------
# "O BELIEVERS" VS "O PEOPLE"
# ----------------------------------------------------------------------------
st.markdown("## 🕌 \"O Believers\" vs \"O People\"")
st.markdown(
    "It is commonly noted that Medinan verses favor addressing **\"يَـٰٓأَيُّهَا ٱلَّذِينَ ءَامَنُوا۟\" (O believers)**, "
    "while Meccan verses favor the broader **\"يَـٰٓأَيُّهَا ٱلنَّاسُ\" (O people)**. Testing this against the dataset:"
)

st.dataframe(phrase_summary.rename(columns={'has_believers': 'O Believers', 'has_people': 'O People'}))

plot_df = phrase_summary.reset_index().melt(
    id_vars='place_of_revelation', var_name='phrase', value_name='count'
)
plot_df['phrase'] = plot_df['phrase'].map({'has_believers': 'O Believers', 'has_people': 'O People'})

fig, ax = plt.subplots(figsize=(7, 5))
sns.barplot(data=plot_df, x='phrase', y='count', hue='place_of_revelation', palette=['#1c6b45', '#d4af37'], ax=ax)
ax.set_title('Occurrences of "O Believers" vs "O People" — Meccan vs Medinan')
ax.set_ylabel('Number of ayahs')
st.pyplot(fig)

st.markdown(
    "**Insight:** All 89 occurrences of *\"O believers\"* appear exclusively in Medinan surahs — "
    "a perfect split with zero exceptions. *\"O people\"* is more evenly distributed (10 Meccan, 10 Medinan), "
    "so the Medinan association with *\"O believers\"* is strongly confirmed, while the Meccan "
    "association with *\"O people\"* is only partially supported by the data."
)
