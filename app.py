import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_squared_error
import umap.umap_ as umap
import io
import zipfile

st.set_page_config(page_title="SCP-Analyst", layout="wide")

# --- Helper Functions ---
def get_numeric_df(df):
    """Extracts only the sample columns (numeric) from the dataset."""
    cols_to_drop = ['Protein.Group', 'Genes']
    existing_drop = [c for c in cols_to_drop if c in df.columns]
    return df.drop(columns=existing_drop)

def print_metrics(df_num, title="Current Data Metrics"):
    """Prints number of blanks, samples, and features."""
    num_samples = df_num.shape[1]
    num_features = df_num.shape[0]
    blanks = df_num.isna().sum().sum()
    st.markdown(f"**{title}** ➔ **Samples:** {num_samples} | **Features:** {num_features} | **Missing Values (Blanks):** {blanks}")

def temp_impute_for_dr(df_num):
    """Temporary median imputation strictly for PCA/UMAP algorithms that fail with NaNs. 
    Does NOT replace NaNs with 0, and does NOT affect the actual dataset."""
    return df_num.T.fillna(df_num.T.median()).T.fillna(df_num.min().min())

def compute_tic_norm(df_num):
    tics = df_num.sum(axis=0, skipna=True)
    median_tic = tics.median()
    df_norm = (df_num / tics) * median_tic
    return df_norm

def plot_scatter_with_borders(df_plot, x_col, y_col, primary_grp, secondary_grp, primary_colors, title):
    """Generates scatter plots where fill=Secondary Group and border=Primary Group."""
    fig = go.Figure()
    
    sec_groups = df_plot[secondary_grp].unique() if secondary_grp != "Nil" else ['All Samples']
    
    # Use Plotly's discrete color sequence
    color_seq = px.colors.qualitative.Plotly
    
    for i, sg in enumerate(sec_groups):
        sub_df = df_plot[df_plot[secondary_grp] == sg] if secondary_grp != "Nil" else df_plot
        
        # Border colors based on Primary Group
        if primary_grp != "Nil":
            line_colors = [primary_colors.get(pg, '#000000') for pg in sub_df[primary_grp]]
        else:
            line_colors = 'black'
            
        # Fill colors based on Secondary Group
        fill_color = color_seq[i % len(color_seq)] if secondary_grp != "Nil" else 'lightgrey'
        
        fig.add_trace(go.Scatter(
            x=sub_df[x_col], y=sub_df[y_col],
            mode='markers',
            name=str(sg),
            marker=dict(
                color=fill_color,
                line=dict(color=line_colors, width=2.5),
                size=10
            ),
            text=sub_df['Sample_ID']
        ))
        
    fig.update_layout(title=title, xaxis_title=x_col, yaxis_title=y_col, template="plotly_white")
    return fig

def get_best_k_elbow(df_num, max_k=9):
    """Simulates an elbow plot to find the optimal k for kNN imputation."""
    # Find rows with fewest missing values to create a complete reference matrix
    missing_counts = df_num.isna().sum(axis=1)
    dense_rows = df_num.loc[missing_counts.nsmallest(min(50, df_num.shape[0])).index].dropna(axis=1)
    
    if dense_rows.shape[1] < 5:
        # Fallback if dataset is entirely sparse
        return 5, None, None
        
    # Introduce 10% artificial missingness
    np.random.seed(42)
    mask = np.random.rand(*dense_rows.shape) < 0.10
    masked_data = dense_rows.copy()
    masked_data[mask] = np.nan
    
    k_values = list(range(1, max_k + 1, 2))
    errors = []
    
    for k in k_values:
        imputer = KNNImputer(n_neighbors=k)
        imputed = imputer.fit_transform(masked_data.T).T
        mse = mean_squared_error(dense_rows[mask], imputed[mask])
        errors.append(mse)
        
    best_k = k_values[np.argmin(errors)]
    
    # Plotting the Elbow
    fig = go.Figure(data=go.Scatter(x=k_values, y=errors, mode='lines+markers'))
    fig.update_layout(title="kNN Elbow Plot (RMSE vs k)", xaxis_title="k (Neighbors)", yaxis_title="Mean Squared Error", height=300)
    
    return best_k, fig, errors

# --- State Management ---
if 'step' not in st.session_state: st.session_state.step = 1
def next_step(step_num):
    st.session_state.step = step_num

if 'df_raw' not in st.session_state: st.session_state.df_raw = None
if 'meta' not in st.session_state: st.session_state.meta = None
if 'df_filtered' not in st.session_state: st.session_state.df_filtered = None
if 'meta_filtered' not in st.session_state: st.session_state.meta_filtered = None
if 'df_mv' not in st.session_state: st.session_state.df_mv = None
if 'df_norm' not in st.session_state: st.session_state.df_norm = None

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("SCP-Analyst Setup")

data_file = st.sidebar.file_uploader("Upload Dataset CSV", type=['csv'])
meta_file = st.sidebar.file_uploader("Upload Metadata CSV", type=['csv'])

group_cols = []
primary_group = "Nil"
primary_colors = {}
group_types = {}

if data_file and meta_file:
    if st.session_state.df_raw is None:
        df = pd.read_csv(data_file, na_values=["", "NA", "NaN", " "])
        meta = pd.read_csv(meta_file)
        
        # Validation
        if 'Protein.Group' not in df.columns or 'Genes' not in df.columns:
            st.sidebar.error("Dataset must contain 'Protein.Group' and 'Genes'.")
        elif 'Experiment_Name' not in meta.columns or 'Sample_ID' not in meta.columns:
            st.sidebar.error("Metadata must contain 'Experiment_Name' and 'Sample_ID'.")
        else:
            sample_cols = get_numeric_df(df).columns.tolist()
            meta_samples = meta['Experiment_Name'].tolist()
            missing_in_meta = list(set(sample_cols) - set(meta_samples))
            missing_in_data = list(set(meta_samples) - set(sample_cols))
            
            if not missing_in_meta and not missing_in_data:
                st.sidebar.success(f"✅ Matched {len(sample_cols)} samples.")
                st.session_state.df_raw = df
                st.session_state.meta = meta
                st.session_state.df_filtered = df.copy()
                st.session_state.meta_filtered = meta.copy()
            else:
                st.sidebar.error("Sample mismatch. Check dataset/metadata.")

if st.session_state.meta is not None:
    meta = st.session_state.meta
    potential_groups = [c for c in meta.columns if c not in ['Experiment_Name', 'Sample_ID']]
    group_cols = st.sidebar.multiselect("Choose Grouping Headers", potential_groups)
    
    for g in group_cols:
        group_types[g] = st.sidebar.selectbox(f"Data Type for '{g}'", ["Discrete", "Continuous"], key=f"type_{g}")
    
    primary_group = st.sidebar.selectbox("Primary Group", ["Nil"] + group_cols)
    
    if primary_group != "Nil":
        st.sidebar.markdown(f"**Colors for Primary Group ({primary_group})**")
        unique_vals = meta[primary_group].dropna().unique()
        
        primary_filter = st.sidebar.selectbox("Filter analysis to specific Primary Group value:", ["All"] + list(unique_vals))
        
        # Apply primary filter globally to the current active states if changed
        if primary_filter != "All":
            valid_samples = meta[meta[primary_group] == primary_filter]['Experiment_Name'].tolist()
            valid_samples_in_data = [s for s in valid_samples if s in st.session_state.df_raw.columns]
            
            st.session_state.df_filtered = pd.concat([st.session_state.df_raw[['Protein.Group', 'Genes']], st.session_state.df_raw[valid_samples_in_data]], axis=1)
            st.session_state.meta_filtered = meta[meta['Experiment_Name'].isin(valid_samples_in_data)]
        else:
            st.session_state.df_filtered = st.session_state.df_raw.copy()
            st.session_state.meta_filtered = meta.copy()
            
        # Hardcoded hex list to prevent Streamlit exception
        hex_colors = [
            '#E41A1C', '#377EB8', '#4DAF4A', '#984EA3', '#FF7F00', 
            '#EEEE22', '#A65628', '#F781BF', '#999999', '#636EFA', 
            '#EF553B', '#00CC96', '#AB63FA', '#FFA15A'
        ]
        
        for i, val in enumerate(unique_vals):
            default_color = hex_colors[i % len(hex_colors)]
            primary_colors[val] = st.sidebar.color_picker(f"Color for {str(val)}", default_color)

# ==========================================
# MAIN PAGE
# ==========================================
st.title("Single Cell Proteomics Analyst (SCP-Analyst)")

# --- Section 1: Summary ---
if st.session_state.step >= 1 and st.session_state.df_raw is not None:
    st.header("Data Summary")
    df_num = get_numeric_df(st.session_state.df_filtered)
    print_metrics(df_num)
    
    if st.button("Next: PCA & Outliers", on_click=next_step, args=(2,)): pass
    st.divider()

# --- Section 2: PCA & Outliers ---
if st.session_state.step >= 2:
    st.header("PCA & Remove Outliers")
    print_metrics(get_numeric_df(st.session_state.df_filtered))
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("PCA Plot")
        secondary_group = st.selectbox("Secondary Group (Fill Color)", ["Nil"] + group_cols)
        
        df_num = get_numeric_df(st.session_state.df_filtered)
        meta_filt = st.session_state.meta_filtered
        
        if df_num.shape[1] > 2:
            df_pca_input = temp_impute_for_dr(df_num).T
            pca = PCA(n_components=2)
            pcs = pca.fit_transform(df_pca_input)
            
            pca_df = pd.DataFrame(data=pcs, columns=[f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)'])
            pca_df['Experiment_Name'] = df_num.columns
            pca_df = pca_df.merge(meta_filt, on='Experiment_Name', how='left')
            
            fig_pca = plot_scatter_with_borders(
                pca_df, 
                pca_df.columns[0], pca_df.columns[1], 
                primary_group, secondary_group, 
                primary_colors, "PCA Projection"
            )
            st.plotly_chart(fig_pca, use_container_width=True)
            st.caption("Note: PCA requires a complete matrix. Temporary median-imputation was used algorithmically to plot this, but underlying dataset blanks remain.")

    with col2:
        st.subheader("Remove Outliers")
        outlier_text = st.text_area("Enter Sample_IDs to remove (one per line):")
        min_proteins = st.number_input("Remove samples with < X proteins:", min_value=0, value=0)
        
        if st.button("Apply Filtering"):
            to_remove = [x.strip() for x in outlier_text.split('\n') if x.strip()]
            exp_to_remove = meta_filt[meta_filt['Sample_ID'].isin(to_remove)]['Experiment_Name'].tolist()
            
            prot_counts = df_num.notna().sum()
            low_prot_samps = prot_counts[prot_counts < min_proteins].index.tolist()
            
            all_to_drop = list(set(exp_to_remove + low_prot_samps))
            valid_drops = [s for s in all_to_drop if s in df_num.columns]
            
            st.session_state.df_filtered = st.session_state.df_filtered.drop(columns=valid_drops)
            st.session_state.meta_filtered = meta_filt[~meta_filt['Experiment_Name'].isin(valid_drops)]
            st.success(f"Removed {len(valid_drops)} samples.")
            st.rerun()
            
    if st.button("Next: Imputation", on_click=next_step, args=(3,)): pass
    st.divider()

# --- Section 3: Imputation ---
if st.session_state.step >= 3:
    st.header("Missing Value Imputation")
    df_num = get_numeric_df(st.session_state.df_filtered)
    print_metrics(df_num, "Pre-Imputation Metrics")
    
    use_group_specific = False
    if primary_group != "Nil":
        use_group_specific = st.checkbox(f"Use Primary Group ({primary_group}) for Group Specific MV estimation?")
        
    mv_option = st.selectbox("Imputation Method:", [
        "No Imputation", 
        "Filtering Only", 
        "No Filtering & kNN Estimation", 
        "Filtering & kNN Estimation"
    ])
    
    threshold = 0
    if "Filtering" in mv_option:
        threshold = st.slider("Filtering Threshold (% valid values required per feature):", 0, 100, 50)
        
    if st.button("Run MV Processing"):
        df_mv_num = df_num.copy()
        meta_filt = st.session_state.meta_filtered
        
        # Filtering Step
        if "Filtering" in mv_option:
            thresh_count = int((threshold / 100.0) * df_mv_num.shape[1])
            valid_mask = df_mv_num.notna().sum(axis=1) >= thresh_count
            df_mv_num = df_mv_num.loc[valid_mask]
            
        # Estimation Step
        if "kNN" in mv_option:
            if use_group_specific and primary_group != "Nil":
                # Group Specific Imputation
                groups = meta_filt[primary_group].unique()
                imputed_parts = []
                for g in groups:
                    g_samps = meta_filt[meta_filt[primary_group] == g]['Experiment_Name'].tolist()
                    g_samps = [s for s in g_samps if s in df_mv_num.columns]
                    if not g_samps: continue
                    
                    sub_df = df_mv_num[g_samps]
                    st.write(f"Calculating Elbow for Group: {g}")
                    best_k, fig, _ = get_best_k_elbow(sub_df)
                    if fig: st.plotly_chart(fig, use_container_width=False)
                    st.success(f"Optimal k selected for {g}: {best_k}")
                    
                    imputer = KNNImputer(n_neighbors=best_k)
                    sub_imp = pd.DataFrame(imputer.fit_transform(sub_df.T).T, columns=sub_df.columns, index=sub_df.index)
                    imputed_parts.append(sub_imp)
                
                df_mv_num = pd.concat(imputed_parts, axis=1)[df_mv_num.columns] # restore order
            else:
                # Global Imputation
                st.write("Calculating Global Elbow...")
                best_k, fig, _ = get_best_k_elbow(df_mv_num)
                if fig: st.plotly_chart(fig, use_container_width=False)
                st.success(f"Optimal global k selected: {best_k}")
                
                imputer = KNNImputer(n_neighbors=best_k)
                df_mv_num = pd.DataFrame(imputer.fit_transform(df_mv_num.T).T, columns=df_mv_num.columns, index=df_mv_num.index)
        
        # Save output
        df_out = st.session_state.df_filtered.loc[df_mv_num.index, ['Protein.Group', 'Genes']].copy()
        df_out = pd.concat([df_out, df_mv_num], axis=1)
        st.session_state.df_mv = df_out
        
        print_metrics(df_mv_num, "Post-Imputation Metrics")
        
    # Box Plots for Imputation
    if st.session_state.df_mv is not None:
        n_groups = len(st.session_state.meta_filtered[primary_group].unique()) if primary_group != "Nil" else 1
        
        def plot_box(data_matrix, title):
            log_data = np.log2(data_matrix + 1)
            plot_samps = log_data.columns[:min(30, len(log_data.columns))] # limit for performance
            melted = log_data[plot_samps].melt(var_name="Experiment_Name", value_name="Log2 Intensity")
            melted = melted.merge(st.session_state.meta_filtered, on="Experiment_Name", how="left")
            
            color_arg = primary_group if primary_group != "Nil" else None
            return px.box(melted, x="Sample_ID", y="Log2 Intensity", color=color_arg, title=title)
            
        fig_raw = plot_box(df_num, "Raw Data")
        fig_mv = plot_box(get_numeric_df(st.session_state.df_mv), "MV Processed Data")
        
        if n_groups < 5:
            c1, c2 = st.columns(2)
            c1.plotly_chart(fig_raw, use_container_width=True)
            c2.plotly_chart(fig_mv, use_container_width=True)
        else:
            st.plotly_chart(fig_raw, use_container_width=True)
            st.plotly_chart(fig_mv, use_container_width=True)

    if st.button("Next: Normalization", on_click=next_step, args=(4,)): pass
    st.divider()

# --- Section 4: Normalization ---
if st.session_state.step >= 4:
    st.header("Normalization")
    target_df = st.session_state.df_mv if st.session_state.df_mv is not None else st.session_state.df_filtered
    print_metrics(get_numeric_df(target_df), "Pre-Normalization Metrics")
    
    if st.button("Apply TIC Normalization"):
        df_num = get_numeric_df(target_df)
        df_norm_num = compute_tic_norm(df_num)
        
        df_norm = target_df[['Protein.Group', 'Genes']].copy()
        df_norm = pd.concat([df_norm, df_norm_num], axis=1)
        st.session_state.df_norm = df_norm
        
        print_metrics(df_norm_num, "Post-Normalization Metrics")
        
    if st.session_state.df_norm is not None:
        n_groups = len(st.session_state.meta_filtered[primary_group].unique()) if primary_group != "Nil" else 1
        
        def plot_norm_box(data_matrix, title):
            log_data = np.log2(data_matrix + 1)
            plot_samps = log_data.columns[:min(30, len(log_data.columns))]
            melted = log_data[plot_samps].melt(var_name="Experiment_Name", value_name="Log2 Intensity")
            melted = melted.merge(st.session_state.meta_filtered, on="Experiment_Name", how="left")
            color_arg = primary_group if primary_group != "Nil" else None
            return px.box(melted, x="Sample_ID", y="Log2 Intensity", color=color_arg, title=title)
            
        fig_pre = plot_norm_box(get_numeric_df(target_df), "Pre-Normalization")
        fig_post = plot_norm_box(get_numeric_df(st.session_state.df_norm), "Post-Normalization")
        
        if n_groups < 5:
            c1, c2 = st.columns(2)
            c1.plotly_chart(fig_pre, use_container_width=True)
            c2.plotly_chart(fig_post, use_container_width=True)
        else:
            st.plotly_chart(fig_pre, use_container_width=True)
            st.plotly_chart(fig_post, use_container_width=True)

    if st.button("Next: UMAP & Exports", on_click=next_step, args=(5,)): pass
    st.divider()

# --- Section 5: UMAP & Exports ---
if st.session_state.step >= 5:
    st.header("UMAP & Feature Analysis")
    
    data_source = st.selectbox("Select Data Source:", ["Raw (Filtered)", "MV Processed", "Normalized"])
    
    plot_df = None
    if data_source == "Raw (Filtered)": plot_df = st.session_state.df_filtered
    elif data_source == "MV Processed": plot_df = st.session_state.df_mv
    elif data_source == "Normalized": plot_df = st.session_state.df_norm
    
    if plot_df is not None:
        df_num = get_numeric_df(plot_df)
        print_metrics(df_num, f"Metrics for {data_source}")
        meta_filt = st.session_state.meta_filtered
        
        secondary_group_umap = st.selectbox("Secondary Group for UMAP (Fill Color)", ["Nil"] + group_cols, key="umap_sec")
        
        # UMAP
        if df_num.shape[1] > 2:
            umap_input = temp_impute_for_dr(df_num).T
            reducer = umap.UMAP(random_state=42)
            embedding = reducer.fit_transform(umap_input)
            
            umap_df = pd.DataFrame(embedding, columns=['UMAP1', 'UMAP2'])
            umap_df['Experiment_Name'] = df_num.columns
            umap_df = umap_df.merge(meta_filt, on='Experiment_Name', how='left')
            
            fig_umap = plot_scatter_with_borders(
                umap_df, 'UMAP1', 'UMAP2', 
                primary_group, secondary_group_umap, 
                primary_colors, "UMAP Projection"
            )
            st.plotly_chart(fig_umap, use_container_width=True)
        
        st.subheader("Feature Expression")
        gene_mode = st.radio("Select Features:", ["All Features (Average)", "Specific Gene", "Multiple Genes (Text)"])
        
        target_expression = None
        feature_name = ""
        if gene_mode == "All Features (Average)":
            target_expression = df_num.mean(axis=0, skipna=True)
            feature_name = "Average of All Features"
        elif gene_mode == "Specific Gene":
            gene_list = plot_df['Genes'].dropna().unique().tolist()
            sel_gene = st.selectbox("Search/Select Gene:", gene_list)
            if sel_gene:
                target_expression = df_num[plot_df['Genes'] == sel_gene].mean(axis=0, skipna=True)
                feature_name = sel_gene
        elif gene_mode == "Multiple Genes (Text)":
            genes_txt = st.text_area("Enter Genes (one per line):")
            g_list = [g.strip() for g in genes_txt.split('\n') if g.strip()]
            if len(g_list) >= 2:
                target_expression = df_num[plot_df['Genes'].isin(g_list)].mean(axis=0, skipna=True)
                feature_name = f"Average of {len(g_list)} Genes"
                
        if target_expression is not None and primary_group != "Nil":
            expr_df = pd.DataFrame({'Experiment_Name': target_expression.index, 'Expression': target_expression.values})
            expr_df = expr_df.merge(meta_filt, on='Experiment_Name', how='left')
            expr_df['Log2 Expression'] = np.log2(expr_df['Expression'] + 1)
            expr_df = expr_df.dropna(subset=['Log2 Expression'])
            
            color_arg = primary_group
            fig_box = px.box(expr_df, x=primary_group, y='Log2 Expression', color=color_arg, points="all", title=f"{feature_name} by {primary_group}")
            
            # 2:1 Layout
            c1, c2 = st.columns([2, 1])
            c1.plotly_chart(fig_box, use_container_width=True)
            
            with c2:
                st.write("**Frequency Table (Non-Missing):**")
                st.dataframe(expr_df[primary_group].value_counts().reset_index().rename(columns={'index': primary_group, primary_group: 'Count'}))

    # Download Package
    st.divider()
    if st.button("Generate Download Package"):
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            if st.session_state.df_filtered is not None:
                zip_file.writestr("Dataset_Filtered.csv", st.session_state.df_filtered.to_csv(index=False))
                zip_file.writestr("Metadata_Filtered.csv", st.session_state.meta_filtered.to_csv(index=False))
            if st.session_state.df_mv is not None:
                zip_file.writestr("Dataset_MV_Processed.csv", st.session_state.df_mv.to_csv(index=False))
            if st.session_state.df_norm is not None:
                zip_file.writestr("Dataset_Normalized.csv", st.session_state.df_norm.to_csv(index=False))
                
        st.download_button(label="📦 Download All Data ZIP", data=zip_buffer.getvalue(), file_name="SCP_Analysis_Export.zip", mime="application/zip")
