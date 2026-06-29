import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
import umap.umap_ as umap
import io
import zipfile

st.set_page_config(page_title="SCP Analysis App", layout="wide")

# --- Helper Functions ---
def get_numeric_df(df):
    """Extracts only the sample columns (numeric) from the dataset."""
    cols_to_drop = ['Protein.Group', 'Genes']
    existing_drop = [c for c in cols_to_drop if c in df.columns]
    return df.drop(columns=existing_drop)

def temp_impute(df_num):
    """Temporary zero/median imputation strictly for dimensionality reduction algorithms that fail with NaNs."""
    return df_num.fillna(0)

def compute_tic_norm(df_num):
    tics = df_num.sum(axis=0, skipna=True)
    median_tic = tics.median()
    df_norm = (df_num / tics) * median_tic
    return df_norm

# --- Session State Initialization ---
if 'df_raw' not in st.session_state: st.session_state.df_raw = None
if 'meta' not in st.session_state: st.session_state.meta = None
if 'df_filtered' not in st.session_state: st.session_state.df_filtered = None
if 'meta_filtered' not in st.session_state: st.session_state.meta_filtered = None
if 'df_mv' not in st.session_state: st.session_state.df_mv = None
if 'df_norm' not in st.session_state: st.session_state.df_norm = None
if 'params' not in st.session_state: st.session_state.params = {}

st.title("Single Cell Proteomics (SCP) Data Analysis")

tabs = st.tabs([
    "1. Data & Meta Upload", 
    "2. Summary", 
    "3. PCA & Outliers", 
    "4. Imputation", 
    "5. Normalization", 
    "6. UMAP & Features", 
    "7. Export All"
])

# ==========================================
# TAB 1: Data & Metadata Upload
# ==========================================
with tabs[0]:
    st.header("1 & 2. Upload Dataset and Metadata")
    
    col1, col2 = st.columns(2)
    with col1:
        data_file = st.file_uploader("Upload Dataset CSV (Requires 'Protein.Group' and 'Genes')", type=['csv'])
    with col2:
        meta_file = st.file_uploader("Upload Metadata CSV (Requires 'Experiment_Name' and 'Sample_ID')", type=['csv'])

    if data_file and meta_file:
        # Load dataset, explicitly setting empty strings to NaN
        df = pd.read_csv(data_file, na_values=["", "NA", "NaN", " "])
        meta = pd.read_csv(meta_file)

        if 'Protein.Group' not in df.columns or 'Genes' not in df.columns:
            st.error("Dataset must contain 'Protein.Group' and 'Genes' columns.")
        elif 'Experiment_Name' not in meta.columns or 'Sample_ID' not in meta.columns:
            st.error("Metadata must contain 'Experiment_Name' and 'Sample_ID' columns.")
        else:
            sample_cols = get_numeric_df(df).columns.tolist()
            meta_samples = meta['Experiment_Name'].tolist()
            
            missing_in_meta = list(set(sample_cols) - set(meta_samples))
            missing_in_data = list(set(meta_samples) - set(sample_cols))
            
            if not missing_in_meta and not missing_in_data:
                st.success(f"✅ Successful! All {len(sample_cols)} samples match between Dataset and Metadata.")
                st.session_state.df_raw = df
                st.session_state.meta = meta
                if st.session_state.df_filtered is None:
                    st.session_state.df_filtered = df.copy()
                    st.session_state.meta_filtered = meta.copy()
            else:
                st.error("Mismatch found between Dataset samples and Metadata Experiment_Names!")
                if missing_in_meta: st.warning(f"{len(missing_in_meta)} samples in Dataset missing from Metadata: {missing_in_meta[:5]}...")
                if missing_in_data: st.warning(f"{len(missing_in_data)} samples in Metadata missing from Dataset: {missing_in_data[:5]}...")
                st.stop()
                
        if st.session_state.meta is not None:
            st.markdown("### Choose Grouping Headers")
            group_options = [c for c in meta.columns if c not in ['Experiment_Name', 'Sample_ID']]
            selected_groups = st.multiselect("Select columns to use as Groups for downstream analysis:", group_options)
            st.session_state.params['selected_groups'] = selected_groups

# ==========================================
# TAB 2: Summary
# ==========================================
with tabs[1]:
    st.header("3. Data Summary")
    if st.session_state.df_raw is not None:
        df = st.session_state.df_raw
        meta = st.session_state.meta
        groups = st.session_state.params.get('selected_groups', [])
        
        df_num = get_numeric_df(df)
        num_samples = df_num.shape[1]
        num_proteins = df_num.shape[0]
        missing_count = df_num.isna().sum().sum()
        total_cells = num_samples * num_proteins
        missing_pct = (missing_count / total_cells) * 100
        
        st.write(f"**Number of Samples:** {num_samples}")
        st.write(f"**Number of Proteins:** {num_proteins}")
        st.write(f"**Missingness:** {missing_count} features ({missing_pct:.2f}%)")
        
        if groups:
            for grp in groups:
                st.subheader(f"Group: {grp}")
                grp_counts = meta[grp].value_counts().reset_index()
                grp_counts.columns = [grp, 'Number of Samples']
                
                # Avg Intensity
                avg_intensities = []
                for g in grp_counts[grp]:
                    samps = meta[meta[grp] == g]['Experiment_Name'].tolist()
                    valid_samps = [s for s in samps if s in df_num.columns]
                    avg_int = df_num[valid_samps].mean().mean()
                    avg_intensities.append(avg_int)
                grp_counts['Average Intensity'] = avg_intensities
                
                st.dataframe(grp_counts)

# ==========================================
# TAB 3: PCA & Outlier Removal
# ==========================================
with tabs[2]:
    st.header("4. PCA Plot")
    if st.session_state.df_filtered is not None:
        df = st.session_state.df_filtered
        meta = st.session_state.meta_filtered
        df_num = get_numeric_df(df)
        groups = st.session_state.params.get('selected_groups', [])
        
        pca_mode = st.radio("PCA Sample Selection:", ["All Samples", "Group Specific"], horizontal=True)
        
        selected_samps = meta['Experiment_Name'].tolist()
        color_col = None
        
        if pca_mode == "Group Specific" and groups:
            grp_choice = st.selectbox("Select Grouping Variable:", groups)
            color_col = grp_choice
            avail_cats = meta[grp_choice].dropna().unique().tolist()
            selected_cats = st.multiselect(f"Select categories in {grp_choice}:", avail_cats, default=avail_cats)
            selected_samps = meta[meta[grp_choice].isin(selected_cats)]['Experiment_Name'].tolist()
        elif pca_mode == "All Samples" and groups:
            color_col = st.selectbox("Color by:", ["None"] + groups)
            if color_col == "None": color_col = None

        if len(selected_samps) > 2:
            # Prepare PCA data
            df_pca_input = temp_impute(df_num[selected_samps]).T
            pca = PCA(n_components=2)
            pcs = pca.fit_transform(df_pca_input)
            
            pca_df = pd.DataFrame(data=pcs, columns=['PC1', 'PC2'])
            pca_df['Experiment_Name'] = selected_samps
            pca_df = pca_df.merge(meta, on='Experiment_Name', how='left')
            
            fig = px.scatter(
                pca_df, x='PC1', y='PC2', 
                color=color_col if color_col else None,
                hover_data=['Sample_ID'] + groups,
                title="PCA of Samples (Missing values zero-filled for visual only)"
            )
            fig.update_layout(xaxis_title=f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)",
                              yaxis_title=f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
            
            st.plotly_chart(fig, use_container_width=True)
            
            csv_pca = pca_df.to_csv(index=False).encode('utf-8')
            st.download_button("Download PCA_Projected_Loadings.csv", data=csv_pca, file_name="PCA_Projected_Loadings.csv")
            
    st.divider()
    st.header("5. Remove Outliers")
    colA, colB = st.columns(2)
    with colA:
        outlier_text = st.text_area("Enter Sample_IDs to remove (one per line):")
    with colB:
        min_proteins = st.number_input("Remove samples with < X proteins:", min_value=0, value=0)
        
    if st.button("Apply Filtering"):
        df_work = st.session_state.df_filtered
        meta_work = st.session_state.meta_filtered
        
        # Filter by Name
        to_remove = [x.strip() for x in outlier_text.split('\n') if x.strip()]
        exp_to_remove = meta_work[meta_work['Sample_ID'].isin(to_remove)]['Experiment_Name'].tolist()
        
        # Filter by Min Proteins
        df_num = get_numeric_df(df_work)
        prot_counts = df_num.notna().sum()
        low_prot_samps = prot_counts[prot_counts < min_proteins].index.tolist()
        
        all_to_drop = list(set(exp_to_remove + low_prot_samps))
        valid_drops = [s for s in all_to_drop if s in df_work.columns]
        
        st.session_state.df_filtered = df_work.drop(columns=valid_drops)
        st.session_state.meta_filtered = meta_work[~meta_work['Experiment_Name'].isin(valid_drops)]
        
        st.success(f"Removed {len(valid_drops)} samples.")
        
        # Pie Chart
        if groups:
            grp = groups[0]
            pie_data = st.session_state.meta_filtered[grp].value_counts().reset_index()
            pie_data.columns = [grp, 'Count']
            fig2 = px.pie(pie_data, names=grp, values='Count', title=f"Samples per {grp} (After Filtering)")
            st.plotly_chart(fig2)
            st.dataframe(pie_data)

# ==========================================
# TAB 4: Imputation (MV Processing)
# ==========================================
with tabs[3]:
    st.header("6. Missing Value Imputation")
    st.warning("⚠️ Warning: SCP samples are unique profiles. Imputation might alter unique single-cell signatures. Use with caution.")
    
    mv_option = st.radio("Imputation Method:", ["No Imputation", "Filtering Only", "Filtering & kNN Estimation"])
    
    if mv_option != "No Imputation":
        threshold = st.slider("Filtering Threshold (% valid values required per protein):", 0, 100, 50)
        
        if st.button("Run MV Processing"):
            df = st.session_state.df_filtered
            df_num = get_numeric_df(df)
            
            # Filtering
            thresh_count = int((threshold / 100.0) * df_num.shape[1])
            valid_mask = df_num.notna().sum(axis=1) >= thresh_count
            df_mv_num = df_num.loc[valid_mask].copy()
            st.write(f"Proteins remaining after filtering: {df_mv_num.shape[0]} / {df_num.shape[0]}")
            
            if mv_option == "Filtering & kNN Estimation":
                st.info("Applying kNN Imputation (k=5 default for estimation demonstration)...")
                imputer = KNNImputer(n_neighbors=5)
                # Impute on transposed (samples as rows) or proteins as rows? Standard is samples as rows, but in Omics, we impute missing proteins based on similar samples.
                imputed_matrix = imputer.fit_transform(df_mv_num.T).T 
                df_mv_num.iloc[:, :] = imputed_matrix
                
            # Combine back
            df_out = df.loc[valid_mask, ['Protein.Group', 'Genes']].copy()
            df_out = pd.concat([df_out, df_mv_num], axis=1)
            st.session_state.df_mv = df_out
            st.success("Missing Value Processing Complete!")

# ==========================================
# TAB 5: Normalization
# ==========================================
with tabs[4]:
    st.header("7. TIC Normalization")
    
    do_norm = st.radio("Apply TIC Normalization?", ["No", "Yes"])
    if do_norm == "Yes":
        target_df = st.session_state.df_mv if st.session_state.df_mv is not None else st.session_state.df_filtered
        if target_df is not None:
            if st.button("Normalize Data"):
                df_num = get_numeric_df(target_df)
                df_norm_num = compute_tic_norm(df_num)
                
                df_norm = target_df[['Protein.Group', 'Genes']].copy()
                df_norm = pd.concat([df_norm, df_norm_num], axis=1)
                st.session_state.df_norm = df_norm
                st.success("Normalization Complete!")
                
                # Visuals (LogT Boxplots)
                st.subheader("Normalization Effect (Log2 Transformed)")
                log_raw = np.log2(df_num + 1)
                log_norm = np.log2(df_norm_num + 1)
                
                # Melt for plotting (Subsetting top 20 samples for boxplot performance)
                plot_samps = log_raw.columns[:20] 
                melt_raw = log_raw[plot_samps].melt(var_name="Sample", value_name="Log2 Intensity")
                melt_raw['State'] = 'Pre-Norm'
                melt_norm = log_norm[plot_samps].melt(var_name="Sample", value_name="Log2 Intensity")
                melt_norm['State'] = 'Post-Norm'
                
                fig = px.box(pd.concat([melt_raw, melt_norm]), x="Sample", y="Log2 Intensity", color="State")
                st.plotly_chart(fig, use_container_width=True)

# ==========================================
# TAB 6: UMAP & Feature Analysis
# ==========================================
with tabs[5]:
    st.header("8. UMAP Clustering & Feature Analysis")
    
    data_source = st.selectbox("Select Data Source:", ["Raw (Filtered)", "MV Processed", "Normalized"])
    
    # Select corresponding dataframe
    plot_df = None
    if data_source == "Raw (Filtered)": plot_df = st.session_state.df_filtered
    elif data_source == "MV Processed": plot_df = st.session_state.df_mv
    elif data_source == "Normalized": plot_df = st.session_state.df_norm
    
    if plot_df is None:
        st.warning(f"{data_source} data is not available. Please run the previous steps.")
    else:
        df_num = get_numeric_df(plot_df)
        meta = st.session_state.meta_filtered
        groups = st.session_state.params.get('selected_groups', [])
        
        # UI Toggles
        c1, c2, c3 = st.columns(3)
        alpha = c1.slider("Marker Opacity (Alpha)", 0.1, 1.0, 0.8)
        m_size = c2.slider("Marker Size", 2, 20, 6)
        color_grp = c3.selectbox("Color UMAP by:", ["None"] + groups)
        
        # UMAP Calculation
        st.markdown("### UMAP Projection")
        # Impute strictly for UMAP execution
        umap_input = temp_impute(df_num).T
        reducer = umap.UMAP(random_state=42)
        embedding = reducer.fit_transform(umap_input)
        
        umap_df = pd.DataFrame(embedding, columns=['UMAP1', 'UMAP2'])
        umap_df['Experiment_Name'] = df_num.columns
        umap_df = umap_df.merge(meta, on='Experiment_Name', how='left')
        
        fig_umap = px.scatter(
            umap_df, x='UMAP1', y='UMAP2', 
            color=color_grp if color_grp != "None" else None,
            hover_data=['Sample_ID'],
            opacity=alpha
        )
        fig_umap.update_traces(marker=dict(size=m_size))
        st.plotly_chart(fig_umap, use_container_width=True)
        
        # Feature Boxplots
        st.markdown("### Feature Expression Box/Swarm Plots")
        gene_mode = st.radio("Select Features:", ["All Features (Average)", "Specific Gene", "Multiple Genes (Text)"])
        
        target_expression = None
        if gene_mode == "All Features (Average)":
            target_expression = df_num.mean(axis=0, skipna=True)
            feature_name = "Average of All Features"
        elif gene_mode == "Specific Gene":
            gene_list = plot_df['Genes'].dropna().unique().tolist()
            sel_gene = st.selectbox("Search/Select Gene:", gene_list)
            if sel_gene:
                mask = plot_df['Genes'] == sel_gene
                target_expression = df_num[mask].mean(axis=0, skipna=True)
                feature_name = sel_gene
        elif gene_mode == "Multiple Genes (Text)":
            genes_txt = st.text_area("Enter Genes (one per line):")
            g_list = [g.strip() for g in genes_txt.split('\n') if g.strip()]
            if len(g_list) >= 2:
                mask = plot_df['Genes'].isin(g_list)
                target_expression = df_num[mask].mean(axis=0, skipna=True)
                feature_name = f"Average of {len(g_list)} Genes"
            else:
                st.info("Enter at least 2 genes.")
                
        if target_expression is not None and color_grp != "None":
            # Merge with meta
            expr_df = pd.DataFrame({'Experiment_Name': target_expression.index, 'Expression': target_expression.values})
            expr_df = expr_df.merge(meta, on='Experiment_Name', how='left')
            expr_df['Log2 Expression'] = np.log2(expr_df['Expression'] + 1)
            
            # Drop blanks for Raw data
            expr_df = expr_df.dropna(subset=['Log2 Expression'])
            
            fig_box = px.box(expr_df, x=color_grp, y='Log2 Expression', points="all", title=f"{feature_name} Expression by {color_grp}")
            st.plotly_chart(fig_box, use_container_width=True)
            
            # Frequency
            st.write("**Data Frequency (Non-Missing Samples per Group):**")
            st.dataframe(expr_df[color_grp].value_counts())

# ==========================================
# TAB 7: Export All
# ==========================================
with tabs[6]:
    st.header("Download All Data")
    st.write("Generate a ZIP file containing all generated datasets and parameters.")
    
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
                
            # Param.txt
            params_str = "SCP Analysis Parameters:\n====================\n"
            for k, v in st.session_state.params.items():
                params_str += f"{k}: {v}\n"
            zip_file.writestr("Param.txt", params_str)
            
        st.download_button(
            label="📦 Download ZIP Archive",
            data=zip_buffer.getvalue(),
            file_name="SCP_Analysis_Export.zip",
            mime="application/zip"
        )
