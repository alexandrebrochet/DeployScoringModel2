"""Tableau de bord local de monitoring du modèle de scoring V3."""
from pathlib import Path
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / 'data/production/predictions_vps.jsonl'
REPORTS = ROOT / 'results/monitoring'
FEATURES = ['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'EXT_SOURCE_2', 'EXT_SOURCE_3', 'CREDIT_INCOME_PERCENT']
MIN_DRIFT = 500
st.set_page_config(page_title='Scoring Monitor', page_icon='📊', layout='wide')
st.markdown("""<style>
.block-container {padding-top:2rem; max-width:1500px;}
[data-testid="stMetric"] {background:white;border:1px solid #e2e8f0;border-radius:14px;padding:18px;}
[data-testid="stMetricValue"] {font-weight:700;}
[data-testid="stSidebar"] {border-right:1px solid #20304a;}
[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stPlotlyChart"]) {background:white;border-radius:14px;}
</style>""", unsafe_allow_html=True)
with st.sidebar:
    st.title('Scoring Monitor')
    st.caption('MLOps • Credit Risk Model')
    pages = ['Vue d’ensemble', 'Prédictions V3', 'Data drift']
    if 'monitor_page' not in st.session_state:
        st.session_state.monitor_page = pages[0]
    for item in pages:
        if st.button(item, key=f'nav_{item}', type='primary' if st.session_state.monitor_page == item else 'secondary', use_container_width=True):
            st.session_state.monitor_page = item
            st.rerun()
    page = st.session_state.monitor_page
    st.divider()
    st.subheader('Seuils d’alerte')
    error_limit = st.number_input('Erreurs serveur (%)', 0., 100., 5.)
    inference_limit = st.number_input('Inférence P95 (ms)', min_value=0., value=200.)
    response_limit = st.number_input('Réponse P95 (ms)', min_value=0., value=500.)
    st.button('Actualiser les données', use_container_width=True)
    st.divider()
    st.caption('LightGBM · Version 3 · VPS OVH')
    st.caption('OpenClassrooms — Projet MLOps')
st.title(page)
st.caption('Prototype local • Profils synthétiques • Mesures collectées sur le VPS')

if not LOG.exists():
    st.error(f'Fichier absent : {LOG}')
    st.stop()
try:
    logs = pd.read_json(LOG, lines=True, dtype={'model_version': 'string'})
    if logs.empty:
        st.info('Aucun appel enregistré.')
        st.stop()
    logs = logs.drop_duplicates('request_id').copy()
    logs['timestamp'] = pd.to_datetime(logs['timestamp'], utc=True)
    logs = logs.sort_values('timestamp')
except (ValueError, KeyError, OSError) as exc:
    st.error(f'Lecture des logs impossible : {exc}')
    st.stop()
success = logs.loc[logs.status_code.eq(200)].copy()
v3 = success.loc[success.model_version.eq('3')].copy()

# Je conserve les mêmes indicateurs et seuils que dans le notebook.
def style_chart(fig):
    fig.update_layout(template='plotly_white', paper_bgcolor='white', plot_bgcolor='white', margin=dict(l=20,r=20,t=20,b=20), font=dict(color='#334155'), legend=dict(orientation='h', y=1.12))
    return fig

if page == 'Vue d’ensemble':
    rate = logs.status_code.between(500,599).mean()*100
    inf = success.inference_time_ms.quantile(.95)
    resp = success.response_time_ms.quantile(.95)
    cols = st.columns(4)
    cols[0].metric('Requêtes API', len(logs))
    cols[1].metric('Taux de réussite', f'{len(success)/len(logs)*100:.2f} %')
    cols[2].metric('Inférence P95', f'{inf:.2f} ms' if pd.notna(inf) else 'Non évaluable')
    cols[3].metric('Latence P95', f'{resp:.2f} ms' if pd.notna(resp) else 'Non évaluable')
    last_call = logs.timestamp.max().tz_convert('Europe/Paris').strftime('%d/%m/%Y à %H:%M:%S')
    st.caption(f'Dernier appel : {last_call} (Paris) • Erreurs clients 4xx : {logs.status_code.between(400,499).sum()}')
    if len(success)<30:
        st.warning('Peu de prédictions réussies : les percentiles ne sont pas représentatifs.')
    with st.container(border=True):
        st.subheader('Performances de l’API')
        if not success.empty:
            chart = success.reset_index(drop=True).copy()
            chart['Requête'] = range(1,len(chart)+1)
            fig = go.Figure()
            for field,label,color in [('response_time_ms','Réponse','#2563eb'),('inference_time_ms','Inférence','#14b8a6')]:
                fig.add_trace(go.Scatter(x=chart['Requête'], y=chart[field], name=label, mode='lines+markers', marker=dict(size=4), line=dict(color=color,width=2), hovertemplate='%{y:.2f} ms<extra>'+label+'</extra>'))
            fig.update_layout(xaxis_title='Requête (ordre chronologique)',yaxis_title='Durée (ms)',height=340)
            st.plotly_chart(style_chart(fig), use_container_width=True)
        else: st.info('Aucune prédiction réussie.')
    with st.container(border=True):
        st.subheader('État des indicateurs')
        for label,value,limit,unit in [('Erreurs serveur 5xx',rate,error_limit,'%'),('Inférence P95',inf,inference_limit,'ms'),('Réponse P95',resp,response_limit,'ms')]:
            a,b=st.columns([3,1])
            a.write(label)
            if pd.isna(value): b.info('Non évaluable'); continue
            if value>limit: b.error('ALERTE')
            else: b.success('Sous le seuil')
            st.progress(min(float(value/limit),1.) if limit>0 else float(value>0), text=f'{value:.2f} / {limit:g} {unit}')
    with st.expander('Journal détaillé des appels'):
        st.dataframe(logs[['timestamp','status_code','inference_time_ms','response_time_ms']],hide_index=True)
elif page == 'Prédictions V3':
    if v3.empty: st.info('Aucune prédiction V3 réussie.')
    else:
        outputs=pd.json_normalize(v3.outputs.tolist())
        counts=outputs.decision_risk.value_counts().reindex([0,1],fill_value=0)
        a,b,c=st.columns(3)
        a.metric('Prédictions V3',len(outputs))
        b.metric('Risque non signalé',int(counts[0]))
        c.metric('Risque signalé',int(counts[1]))
        a,b=st.columns(2)
        with a:
            with st.container(border=True):
                st.subheader('Répartition des décisions')
                fig=go.Figure(go.Pie(labels=['Risque non signalé','Risque signalé'],values=counts.tolist(),hole=.65,marker=dict(colors=['#14b8a6','#f59e0b']),sort=False))
                st.plotly_chart(style_chart(fig),use_container_width=True)
        with b:
            with st.container(border=True):
                st.subheader('Distribution des scores')
                fig=go.Figure(go.Histogram(x=outputs.probability_default,xbins=dict(start=0,end=1,size=.1),marker_color='#2563eb'))
                # Je matérialise le seuil de classification du modèle V3.
                threshold = float(outputs['threshold'].iloc[0])
                fig.add_vline(x=threshold, line_dash='dash', line_color='#dc2626', line_width=2, annotation_text=f'Seuil : {threshold:.4f}', annotation_position='top right')
                fig.update_layout(xaxis_title='Score de risque',yaxis_title='Effectif',xaxis_range=[0,1])
                st.plotly_chart(style_chart(fig),use_container_width=True)
        st.caption('Score non calibré. Les classes 0 et 1 ne sont pas des décisions d’octroi de crédit.')
else:
    st.subheader('Rapports de simulation')
    st.caption('Résultats de l’expérimentation du notebook, distincts des appels au VPS.')
    for label,name in [('Scénario normal','drift_normal.html'),('Scénario avec dérive','drift_simule.html')]:
        path=REPORTS/name
        if path.exists():
            with st.expander(label):
                components.html(path.read_text(encoding='utf-8'),height=700,scrolling=True)
        else: st.info(f'Rapport absent : {name}. Exécuter le notebook de monitoring.')
    st.progress(min(len(v3)/MIN_DRIFT,1.),text=f'{len(v3)} / {MIN_DRIFT} prédictions V3 — minimum indicatif')
    st.subheader('Analyse des données collectées sur le VPS')
    st.write(f'{len(v3)} prédictions disponibles — minimum retenu pour le prototype : {MIN_DRIFT}.')
    if len(v3) < MIN_DRIFT:
        st.info('Volume insuffisant pour lancer l’analyse de dérive.')
    elif st.button('Analyser les données collectées'):
        try:
            from evidently import Dataset, DataDefinition, Report
            from evidently.presets import DataDriftPreset
            from sklearn.model_selection import train_test_split
            import numpy as np
            df = pd.read_parquet(ROOT / 'data/reference/application_train_light.parquet', columns=FEATURES + ['TARGET'])
            reference, _ = train_test_split(df, test_size=.2, random_state=42, stratify=df.TARGET)
            current = pd.json_normalize(v3.inputs.tolist()).reindex(columns=FEATURES)
            reference = reference[FEATURES].apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf], np.nan)
            current = current.apply(pd.to_numeric, errors='coerce').replace([np.inf,-np.inf], np.nan)
            st.dataframe(pd.DataFrame({'Référence manquante (%)': reference.isna().mean()*100, 'VPS manquante (%)': current.isna().mean()*100}))
            eligible = [c for c in FEATURES if current[c].notna().sum() >= MIN_DRIFT and reference[c].notna().sum() >= MIN_DRIFT]
            excluded = sorted(set(FEATURES)-set(eligible))
            if excluded: st.warning('Variables non évaluables : ' + ', '.join(excluded))
            if eligible:
                definition = DataDefinition(numerical_columns=eligible)
                result = Report([DataDriftPreset()]).run(current_data=Dataset.from_pandas(current[eligible], data_definition=definition), reference_data=Dataset.from_pandas(reference[eligible], data_definition=definition))
                REPORTS.mkdir(parents=True, exist_ok=True)
                path = REPORTS / 'drift_production.html'
                result.save_html(str(path))
                components.html(path.read_text(encoding='utf-8'), height=700, scrolling=True)
            else: st.info('Aucune variable suffisamment renseignée.')
        except Exception as exc:
            st.error(f'Analyse impossible : {exc}')
    st.caption('Analyse limitée aux cinq variables du notebook. Une dérive ne démontre pas une baisse de performance.')
