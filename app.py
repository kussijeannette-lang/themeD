# ============================================================================
# app_complete.py
# Thème D : Établissement scolaire secondaire
# ============================================================================

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from sklearn.decomposition import PCA
import base64
from datetime import datetime
import io
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Analyse Statistique des Élèves",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Style CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
        border-bottom: 4px solid #1f77b4;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.8rem;
        color: #2c3e50;
        padding: 0.5rem 0;
        border-left: 5px solid #1f77b4;
        padding-left: 1rem;
        margin: 1.5rem 0;
        font-weight: bold;
    }
    .metric-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        padding: 1.2rem;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
        margin: 0.5rem 0;
        border: 1px solid #dee2e6;
    }
    .metric-card:hover {
        transform: translateY(-5px);
        transition: all 0.3s ease;
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    .footer {
        text-align: center;
        color: #666;
        padding: 1rem;
        margin-top: 2rem;
        border-top: 1px solid #ddd;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# FONCTIONS DE GÉNÉRATION
# ============================================================================

def generer_graine(nom_complet):
    """Transforme un nom complet en graine numérique."""
    nom_propre = nom_complet.upper().replace(" ", "").replace("-", "")
    
    # Suppression des accents
    accents = {
        'É': 'E', 'È': 'E', 'Ê': 'E', 'Ë': 'E',
        'À': 'A', 'Â': 'A', 'Ä': 'A',
        'Î': 'I', 'Ï': 'I',
        'Ô': 'O', 'Ö': 'O',
        'Ù': 'U', 'Û': 'U', 'Ü': 'U',
        'Ç': 'C'
    }
    for accent, lettre in accents.items():
        nom_propre = nom_propre.replace(accent, lettre)
    
    h = 0
    MOD = 2**32 - 1
    for i, char in enumerate(nom_propre):
        h = (h * 31 + ord(char) * (i + 1)) % MOD
    for i in range(len(nom_propre) - 1):
        h = (h * 37 + ord(nom_propre[i]) * ord(nom_propre[i+1])) % MOD
    return h

def generer_donnees(graine, n_eleves=500):
    """Génère des données réalistes d'élèves."""
    np.random.seed(graine)
    
    # Heures d'étude (2-20h)
    heures_etude = np.random.beta(2, 2, n_eleves) * 18 + 2
    heures_etude = np.round(heures_etude, 1)
    
    # Notes (corrélées avec les heures)
    bruit = np.random.normal(0, 1.5, n_eleves)
    notes = 0.7 * heures_etude + 4 + bruit
    notes = np.clip(notes, 0, 20)
    notes = np.round(notes, 2)
    
    # Absences
    base_absences = np.random.poisson(3, n_eleves)
    facteur_absences = 1 - (notes / 20) * 0.6
    absences = np.round(base_absences * facteur_absences)
    absences = np.clip(absences, 0, 15)
    absences = absences.astype(int)
    
    # Orientation
    orientation_base = np.where((notes >= 12) & (heures_etude >= 10), 1, 0)
    exceptions = np.random.random(n_eleves) < 0.08
    orientation = np.where(exceptions, 1 - orientation_base, orientation_base)
    
    df = pd.DataFrame({
        'Matricule': [f'E{str(i+1).zfill(3)}' for i in range(n_eleves)],
        'Note_Maths': notes,
        'Heures_Etude': heures_etude,
        'Absences': absences,
        'Orientation': orientation
    })
    df['Orientation_Label'] = df['Orientation'].map({0: 'Littéraire', 1: 'Scientifique'})
    return df

# ============================================================================
# FONCTIONS D'ANALYSE 
# ============================================================================

def calculer_statistiques(data):
    """Calcule toutes les statistiques descriptives."""
    data_clean = data.dropna()
    try:
        mode_result = stats.mode(data_clean)
        if hasattr(mode_result, 'mode'):
            mode_value = mode_result.mode[0] if len(mode_result.mode) > 0 else np.nan
        else:
            mode_value = mode_result[0][0] if len(mode_result[0]) > 0 else np.nan
    except Exception:
        try:
            mode_value = data_clean.mode()[0] if len(data_clean.mode()) > 0 else np.nan
        except:
            mode_value = np.nan
    
    return {
        'Moyenne': np.mean(data_clean),
        'Médiane': np.median(data_clean),
        'Mode': mode_value,
        'Variance': np.var(data_clean),
        'Écart-type': np.std(data_clean),
        'Minimum': np.min(data_clean),
        'Maximum': np.max(data_clean),
        'Étendue': np.max(data_clean) - np.min(data_clean),
        'Q1': np.percentile(data_clean, 25),
        'Q3': np.percentile(data_clean, 75),
        'Coefficient_variation': np.std(data_clean) / np.mean(data_clean) if np.mean(data_clean) != 0 else 0
    }

def detecter_outliers(data):
    data_clean = data.dropna()
    Q1 = np.percentile(data_clean, 25)
    Q3 = np.percentile(data_clean, 75)
    IQR = Q3 - Q1
    borne_inf = Q1 - 1.5 * IQR
    borne_sup = Q3 + 1.5 * IQR
    outliers = data_clean[(data_clean < borne_inf) | (data_clean > borne_sup)]
    return outliers, borne_inf, borne_sup

def creer_graphiques(data, titre=""):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    ax1.hist(data, bins=20, edgecolor='black', alpha=0.7, color='skyblue', density=True)
    ax1.axvline(np.mean(data), color='red', linestyle='--', linewidth=2, label=f'Moyenne: {np.mean(data):.2f}')
    ax1.axvline(np.median(data), color='green', linestyle='--', linewidth=2, label=f'Médiane: {np.median(data):.2f}')
    ax1.set_xlabel(titre, fontsize=12)
    ax1.set_ylabel('Densité', fontsize=12)
    ax1.set_title(f'Distribution de {titre}', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    bp = ax2.boxplot(data, vert=True, patch_artist=True)
    bp['boxes'][0].set_facecolor('lightblue')
    ax2.set_title(f'Boîte à moustaches de {titre}', fontsize=14, fontweight='bold')
    ax2.set_ylabel(titre, fontsize=12)
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def regression_lineaire(df, var_x, var_y):
    X = df[var_x].values.reshape(-1, 1)
    y = df[var_y].values
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    residus = y - y_pred
    erreur_std = np.std(residus)
    r2 = model.score(X, y)
    equation = f"y = {model.coef_[0]:.3f}x + {model.intercept_:.3f}"
    return model, r2, equation, erreur_std

def creer_plot_regression(df, var_x, var_y):
    model, r2, equation, erreur_std = regression_lineaire(df, var_x, var_y)
    X = df[var_x].values.reshape(-1, 1)
    y_pred = model.predict(X)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    ax1.scatter(df[var_x], df[var_y], alpha=0.5, color='steelblue', s=30)
    ax1.plot(df[var_x], y_pred, color='red', linewidth=2, label='Régression linéaire')
    
    corr = df[var_x].corr(df[var_y])
    ax1.set_xlabel(var_x.replace('_', ' '), fontsize=12)
    ax1.set_ylabel(var_y.replace('_', ' '), fontsize=12)
    ax1.set_title(f'Corrélation: {corr:.3f} | R² = {r2:.3f}', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    residus = df[var_y] - y_pred
    ax2.hist(residus, bins=20, edgecolor='black', alpha=0.7, color='lightgreen')
    ax2.axvline(0, color='red', linestyle='--', linewidth=2)
    ax2.set_title('Distribution des résidus', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Résidu', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

# ============================================================================
# INITIALISATION DE LA SESSION
# ============================================================================
if 'df' not in st.session_state:
    st.session_state.df = None
if 'graine' not in st.session_state:
    st.session_state.graine = None
if 'nom_chef' not in st.session_state:
    st.session_state.nom_chef = "GHOGUIATEUTSIADORAKELCY"
if 'resultats_models' not in st.session_state:
    st.session_state.resultats_models = None
if 'scaler_model' not in st.session_state:
    st.session_state.scaler_model = None

LISTE_CHEFS = ["GHOGUIATEUTSIADORAKELCY", "KUSSI KOUAM JEANNETTE"]

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.markdown("### 🗺️ Navigation")
    pages = {
        " Accueil": "accueil",
        " Génération des données": "generation",
        " Analyse descriptive": "univariee",
        " Analyse des relations": "bivariee",
        " Profils d'élèves": "clustering",
        " Orientation automatique": "classification",
        " Rapport de synthèse": "rapport"
    }
    
    page = st.radio("", list(pages.keys()))
    page_key = pages[page]
    
    st.divider()
    
    if st.session_state.df is not None:
        df = st.session_state.df
        st.markdown("### 📊 Données chargées")
        st.caption(f"👥 {len(df)} élèves")
        st.caption(f"🔑 Graine : {st.session_state.graine}")
        st.caption(f"👤 Par : {st.session_state.nom_chef}")
        
        csv = df.to_csv(index=False)
        b64 = base64.b64encode(csv.encode()).decode()
        href = f'<a href="data:file/csv;base64,{b64}" download="eleves_{st.session_state.graine}.csv">⬇️ Télécharger CSV</a>'
        st.markdown(href, unsafe_allow_html=True)
    
    st.divider()
    st.caption("🔬 INF232 - GROUPE 75 - TP 2026")

# ============================================================================
# PAGE ACCUEIL
# ============================================================================
if page_key == "accueil":
    st.markdown('<h1 class="main-header"> Application d\'Analyse Statistique des Élèves du Secondaire</h1>', unsafe_allow_html=True)
    st.markdown("<h3 style='text-align: center;'>Thème D : Établissement scolaire secondaire</h3>", unsafe_allow_html=True)
    st.divider()
    
    if st.session_state.df is not None:
        df = st.session_state.df
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f'<div class="metric-card"><h4>Total élèves</h4><h2>{len(df)}</h2></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><h4>Moyenne Maths</h4><h2>{df["Note_Maths"].mean():.2f}/20</h2></div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="metric-card"><h4>Scientifiques</h4><h2>{len(df[df["Orientation"] == 1])}</h2></div>', unsafe_allow_html=True)
        with col4:
            st.markdown(f'<div class="metric-card"><h4>Littéraires</h4><h2>{len(df[df["Orientation"] == 0])}</h2></div>', unsafe_allow_html=True)
        
        st.divider()
        colA, colB = st.columns(2)
        with colA:
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.histplot(df['Note_Maths'], bins=20, kde=True, ax=ax, color='skyblue')
            st.pyplot(fig)
        with colB:
            fig, ax = plt.subplots(figsize=(6, 4))
            df['Orientation_Label'].value_counts().plot.pie(autopct='%1.1f%%', ax=ax, colors=['#ff9999', '#66b3ff'])
            st.pyplot(fig)
    else:
        st.info("💡 Veuillez générer les données dans l'onglet 'Génération des données'")

# ============================================================================
# PAGE GÉNÉRATION
# ============================================================================
elif page_key == "generation":
    st.markdown('<h2 class="sub-header"> ⚙️ Génération des données</h2>', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### 🛠️ Configuration")
        idx_def = 0 if st.session_state.nom_chef == LISTE_CHEFS[0] else 1
        nom = st.selectbox("Sélectionner le chef de groupe", LISTE_CHEFS, index=idx_def)
        n_eleves = st.number_input("Nombre d'élèves", min_value=100, max_value=1000, value=500, step=50)
        
        if st.button("🚀 Générer", type="primary", use_container_width=True):
            graine = generer_graine(nom)
            st.session_state.df = generer_donnees(graine, n_eleves)
            st.session_state.graine = graine
            st.session_state.nom_chef = nom
            st.session_state.resultats_models = None # Reset models for new data
            st.rerun()
            
    with col2:
        if st.session_state.df is not None:
            st.write(f"### Données actives pour {st.session_state.nom_chef} (Graine: {st.session_state.graine})")
            st.dataframe(st.session_state.df.head(10), use_container_width=True)

# ============================================================================
# PAGE ANALYSE UNIVARIÉE
# ============================================================================
elif page_key == "univariee":
    st.markdown('<h2 class="sub-header"> 📈 Analyse descriptive univariée</h2>', unsafe_allow_html=True)
    if st.session_state.df is None:
        st.warning("⚠️ Générez d'abord les données dans le second onglet.")
    else:
        df = st.session_state.df
        variable = st.selectbox("Sélectionner la variable à analyser", ['Note_Maths', 'Heures_Etude', 'Absences'])
        
        col1, col2 = st.columns([1, 2])
        with col1:
            st.write(pd.DataFrame.from_dict(calculer_statistiques(df[variable]), orient='index', columns=['Valeur']))
        with col2:
            st.pyplot(creer_graphiques(df[variable], variable))

# ============================================================================
# PAGE ANALYSE BIVARIÉE (Corrigée pour TOUJOURS afficher les graphiques)
# ============================================================================
elif page_key == "bivariee":
    st.markdown('<h2 class="sub-header"> 🔗 Analyse des relations (Bivariée)</h2>', unsafe_allow_html=True)
    if st.session_state.df is None:
        st.warning("⚠️ Aucune donnée disponible. Veuillez en générer depuis l'onglet dédié.")
    else:
        df = st.session_state.df
        col1, col2 = st.columns(2)
        with col1:
            var_x = st.selectbox("Variable indépendante (X)", ['Heures_Etude', 'Absences'])
        with col2:
            var_y = st.selectbox("Variable cible (Y)", ['Note_Maths'])
            
        # Affichage garanti sans obstruction de bouton
        st.pyplot(creer_plot_regression(df, var_x, var_y))

# ============================================================================
# PAGE CLUSTERING
# ============================================================================
elif page_key == "clustering":
    st.markdown('<h2 class="sub-header"> 👥 Profils d\'élèves (K-Means)</h2>', unsafe_allow_html=True)
    if st.session_state.df is None:
        st.warning("⚠️ Générez d'abord les données.")
    else:
        df = st.session_state.df
        k = st.slider("Nombre de groupes (k)", 2, 5, 3)
        
        X = df[['Note_Maths', 'Heures_Etude', 'Absences']].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)
        
        fig, ax = plt.subplots(figsize=(8, 4))
        scatter = ax.scatter(df['Heures_Etude'], df['Note_Maths'], c=clusters, cmap='viridis', alpha=0.8)
        ax.set_xlabel("Heures d'étude")
        ax.set_ylabel("Note en mathématiques")
        plt.colorbar(scatter, ax=ax, label="Cluster")
        st.pyplot(fig)

# ============================================================================
# PAGE CLASSIFICATION
# ============================================================================
elif page_key == "classification":
    st.markdown('<h2 class="sub-header"> 🧭 Orientation automatique (Machine Learning)</h2>', unsafe_allow_html=True)
    if st.session_state.df is None:
        st.warning("⚠️ Générez d'abord les données.")
    else:
        df = st.session_state.df
        X = df[['Note_Maths', 'Heures_Etude', 'Absences']].values
        y = df['Orientation'].values
        
        if st.button("⚡ Entraîner / Mettre à jour les modèles ML", type="primary"):
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
            scaler = StandardScaler()
            X_train_sc = scaler.fit_transform(X_train)
            X_test_sc = scaler.transform(X_test)
            
            models = {
                'Arbre de décision': DecisionTreeClassifier(max_depth=4, random_state=42),
                'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
                'Régression logistique': LogisticRegression(random_state=42)
            }
            
            res_dict = {}
            for name, mod in models.items():
                X_tr = X_train_sc if name != 'Arbre de décision' else X_train
                X_te = X_test_sc if name != 'Arbre de décision' else X_test
                mod.fit(X_tr, y_train)
                preds = mod.predict(X_te)
                res_dict[name] = {
                    'acc': accuracy_score(y_test, preds),
                    'f1': f1_score(y_test, preds),
                    'instance': mod
                }
            st.session_state.resultats_models = res_dict
            st.session_state.scaler_model = scaler
            st.success("Modèles synchronisés !")

        if st.session_state.resultats_models is not None:
            res = st.session_state.resultats_models
            st.write("### 📊 Performance des algorithmes")
            perf_df = pd.DataFrame({k: {'Précision global (Accuracy)': v['acc'], 'Score F1': v['f1']} for k, v in res.items()}).T
            st.dataframe(perf_df)
            
            st.markdown("### 🔮 Simulateur d'Orientation Individuelle")
            c1, c2, c3 = st.columns(3)
            n_m = c1.number_input("Note de maths", 0.0, 20.0, 11.5)
            h_e = c2.number_input("Heures d'étude hebdomadaires", 0.0, 30.0, 12.0)
            abs_j = c3.number_input("Nombre d'absences", 0, 30, 2)
            
            best_model_name = perf_df['Précision global (Accuracy)'].idxmax()
            best_model = res[best_model_name]['instance']
            
            input_data = np.array([[n_m, h_e, abs_j]])
            if best_model_name != 'Arbre de décision':
                input_data = st.session_state.scaler_model.transform(input_data)
                
            prediction = best_model.predict(input_data)[0]
            label = "Scientifique" if prediction == 1 else "Littéraire"
            st.info(f"💡 Prédiction optimale ({best_model_name}) : Filière conseillée ➔ **{label}**")

# ============================================================================
# PAGE RAPPORT
# ====================================================================
elif page_key == "rapport":
    st.markdown('<h2 class="sub-header"> 📋 Rapport global condensé</h2>', unsafe_allow_html=True)
    if st.session_state.df is None:
        st.warning("⚠️ Générez d'abord les données.")
    else:
        df = st.session_state.df
        st.write(f"- **Générateur principal choisi :** {st.session_state.nom_chef}")
        st.write(f"- **Volume échantillonné :** {len(df)} apprenants")
        st.write(f"- **Moyenne globale relevée :** {df['Note_Maths'].mean():.2f} / 20")
        st.dataframe(df.describe())

# ============================================================================
# FOOTER MULTI-MEMBRES
# ============================================================================
chefs_footer = " & ".join(LISTE_CHEFS)
st.markdown(f"""
<div class="footer">
    <p>🎓 Module Académique INF232 - Session Technique 2026</p>
    <p>Responsables d'Équipe : <b>{chefs_footer}</b> | Statut de l'environnement : Opérationnel</p>
</div>
""", unsafe_allow_html=True)
