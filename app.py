#IMPORTING LIBRARIES
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.cm as cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from rapidfuzz  import process
from collections import Counter

st.header('Personal Finance Tracker')

#Asking user to upload a dataset - FILE UPLOADER BLOCK
uploaded_file = st.file_uploader('Upload your transaction CSV', type=['csv'])

#If uploaded file is not null
if uploaded_file is not None:
    # Loading Dataset
    data = pd.read_csv(uploaded_file)
    st.write('Preview of the data:')
    st.dataframe(data.head())
    column = data.columns.to_list()
    selected_date_col = st.selectbox('Select Date column', column, key='date_key')
    selected_amt_col = st.selectbox('Select Amount column', column, key='amt_key')
    selected_category_col = st.selectbox('Select Category column', column, key='cat_key')
    st.write('Selected Date Column: ',selected_date_col)
    st.write('Selected Amount column: ',selected_amt_col)
    st.write('Selected Category column:',selected_category_col)

    #Standardization
    st.write('Selected Category Column', selected_category_col)
    
    data['Category'] = data[selected_category_col].astype(str).str.strip().str.lower()
    
    unique_cats = data['Category'].unique().tolist()
    cat_counts = Counter(data['Category'])
    
    cat_map = {}
    
    for cat in unique_cats:
        if not cat_map:
            cat_map[cat] = cat
        else:
            match,score,_ = process.extractOne(cat, list(cat_map.keys()))
            if score > 80:
                if cat_counts[cat] > cat_counts[match]:
                    cat_map[cat] = cat
                else:
                    cat_map[cat] = match
            else:
                cat_map[cat] = cat
    
    data['Category'] = data['Category'].map(cat_map)
    st.write('Unique categories after cleaning', data['Category'].unique())


    # Feature Engineering
    data['Date'] = pd.to_datetime(data[selected_date_col], errors='coerce')
    data['year'] = data['Date'].dt.year
    data['month'] = data['Date'].dt.month
    data['Amount'] = pd.to_numeric(data[selected_amt_col], errors='coerce')
    data['abs_amount'] = data['Amount'].abs()
    data['is_Expense'] = data['Amount'] < 0
    
    # Cleaning Logic
    before_drop = len(data)
    df = data.dropna(subset=['Date', 'Amount']).copy()
    after_drop = len(df)
    removed_rows = before_drop - after_drop
    
    if before_drop > 0:
        percent_removed = (removed_rows/before_drop)*100 
    else:
        percent_removed = 0
        
        
    if percent_removed == 0 :
        st.success('Perfect dataset')
    elif  percent_removed >= 50 :
        st.warning('Something wrong with the uploaded file')
    elif  20 <= percent_removed < 50:
        st.info('Moderate data Loss')
    elif 0 < percent_removed < 20:
        st.info('Normal Data Cleaning')
    
    
    
    mean = df['abs_amount'].mean()
    std = df['abs_amount'].std()
    df['z_score'] = (df['abs_amount']- mean) / std

    df['is_anomaly'] = df['z_score'].abs() > 3
        
    #CALCULATIONS
    total_transactions = len(df)
    total_spending = df[df['Amount'] < 0]['abs_amount'].sum()
    total_income = df[df['Amount'] > 0]['Amount'].sum()
    total_anomalies = df['is_anomaly'].sum()
    
    #Creating Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        " MONTHLY TRENDS",
        " CATEGORY ANALYSIS",
        " ANOMALY DETECTION",
        " SPENDING CLUSTERS",
        'DOWNLOAD REPORT'
    ])
    


    with tab1:
        #Monthly Spending Analysis 
        st.header('Monthly Spending Trends')
        st.markdown("""
        **Insight:**  
        This chart shows your total spending per month. Use the slider to focus on a specific month.
        """)
        monthly_spend = (
            df.groupby(['year','month'])
            ['abs_amount']
            .sum()
            .reset_index()
        )

        monthly_spend['date'] = pd.to_datetime(
            monthly_spend[['year','month']].assign(day=1)
        )
        monthly_spend = monthly_spend.sort_values(by='date')
        available_months = sorted(monthly_spend['month'].unique())
        selected_month = st.selectbox('Pick month', available_months)
        filtered_monthly = monthly_spend[monthly_spend['month'] == selected_month]
        fig, ax = plt.subplots()
        ax.plot(filtered_monthly['date'], filtered_monthly['abs_amount'], linewidth=2)
        ax.set_xlabel('date')
        ax.tick_params(axis='x', rotation=45)
        ax.set_ylabel('Amount')
        ax.set_title('MONTHLY SPENDING')

        plt.tight_layout()
        st.pyplot(fig)
    
    with tab2:
        #Category Wise Spending Analysis 
        st.header('Category Wise Spending Analysis')
        st.markdown("""
        **Insight:**  
        This chart shows your total spending by category. Use the slider to focus on a specific category.
        """)
        top_n = st.slider('Top N categories',1,10,5)
        total_spend = (
            df.groupby(['Category'])['abs_amount']
            .sum()
            .sort_values(ascending=False)
            .head(top_n)
        )
        total_spend = total_spend.head(top_n)

        fig, ax = plt.subplots()
        colors = ['red' if i==0 else 'skyblue' for i in range(len(total_spend))]
        ax.bar(total_spend.index, total_spend.values, color=colors)
        for i, v in enumerate(total_spend.values):
            ax.text(i, v + 0.5, f"{v:.2f}", ha='center')

        ax.set_xlabel('Category')
        ax.tick_params(axis='x', rotation=45)
        ax.set_ylabel('Total Spending')
        ax.set_title('Category_wise Spending')
        plt.tight_layout()
        st.pyplot(fig)

    with tab3:
        #ANOMALY DETECTION
        st.header("Anomaly Detection")
        st.markdown("""
        **Insight:**  
        This chart shows unusual spending patterns.  
        Red points are anomalies — transactions that are significantly higher than normal.
        """)

        available_anomaly_months = sorted(df['month'].dropna().unique())
        selected_month_anomaly = st.selectbox('Pick month', available_anomaly_months, key='month_slider_anomaly')
        filtered_data = df[df['month'] == selected_month_anomaly]

        fig, ax = plt.subplots()
        ax.scatter(filtered_data['Date'], filtered_data['abs_amount'], color='green', label='Normal', alpha=0.6)
        ax.scatter(filtered_data[filtered_data['is_anomaly']]['Date'], filtered_data[filtered_data['is_anomaly']]['abs_amount'], color='red', label='Anomaly', alpha=0.6)
        ax.set_xlabel('Date')
        ax.tick_params(axis='x', rotation=45)
        ax.set_ylabel('Amount')
        ax.set_title('Anomaly Detection')
        ax.legend()
        plt.tight_layout()
        st.markdown(f"**Number of anomalies this month:** {filtered_data['is_anomaly'].sum()}")
        st.pyplot(fig)
    
    
    with tab4:
        #ML  Integration
        monthly_matrix = pd.pivot_table(
            data = df,
            index = ['year', 'month'],
            columns= 'Category', 
            values='abs_amount',
            aggfunc='sum'
        )
        monthly_matrix = monthly_matrix.fillna(0)
        
        #CHECK
        if len(monthly_matrix) < 2:
            st.info('Not enough monthly data for clustering.')
        else:
            #Scaling the Data 
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(monthly_matrix)


            #Applying Kmeans
            kmeans = KMeans(n_clusters=min(3, len(monthly_matrix)), random_state=42, n_init=10)
            clusters = kmeans.fit_predict(scaled_data)

            monthly_matrix['Clusters'] = clusters

            #Applying PCA 
            st.header("Spending Behavior Clusters")
            st.markdown("""
            **Insight:**  
            Each point represents a month’s spending pattern reduced to two principal components (PC1 & PC2).  
            Colors indicate clusters of similar spending behavior.  
            Use the dropdown to select a cluster and see only its points.
            """)

            # Check if enough category features exist for PCA
            if monthly_matrix.shape[1] < 2:
                st.info("Need at least 2 spending categories for PCA visualization.")
            else:
                pca = PCA(n_components=2)
                components = pca.fit_transform(scaled_data)

                pca_df = pd.DataFrame(
                    data=components,
                    columns=['PC1','PC2']
                )
                pca_df['Cluster'] = clusters


                fig,ax = plt.subplots()
                unique_clusters = sorted(pca_df['Cluster'].unique())
                colors = cm.get_cmap('tab10', len(unique_clusters))

                for i,cluster in enumerate(unique_clusters):
                    clustered_data = pca_df[pca_df['Cluster'] == cluster]
                    
                    ax.scatter(clustered_data['PC1'], clustered_data['PC2'], color=colors(i), label= f'Cluster {cluster}', alpha=0.7)

                ax.set_xlabel('PC1')
                ax.set_ylabel('PC2')
                ax.set_title('Spending Behavior Clusters')
                ax.legend()
                plt.tight_layout()
                st.pyplot(fig)

                #DROP DOWN
                selected_cluster = st.selectbox('Pick a cluster', pca_df['Cluster'].unique(), key='cluster_dropdown')
                cluster_to_color = {cluster: colors(i) for i, cluster in enumerate(unique_clusters)}
                color = cluster_to_color[selected_cluster]
                filtered_df = pca_df[pca_df['Cluster'] == selected_cluster]

                fig,ax = plt.subplots()
                ax.scatter(filtered_df['PC1'], filtered_df['PC2'], label=f'Cluster{selected_cluster}', alpha=0.7, color=color)
                ax.set_xlabel('PC1')
                ax.set_ylabel('PC2')
                ax.set_title('Spending Behavior Cluster')
                ax.legend()
                plt.tight_layout()
                st.pyplot(fig)

    with tab5:
        st.header("Download Personal Finance Report")

        doc = SimpleDocTemplate("finance_report.pdf")
        elements = []

        styles = getSampleStyleSheet()

        # Title
        elements.append(Paragraph("Personal Finance Analysis Report", styles['Title']))
        elements.append(Spacer(1, 0.3 * inch))

        # Summary Section
        summary_text = f"""
        Total Transactions: {total_transactions} <br/>
        Total Spending: {total_spending:.2f} <br/>
        Total Income: {total_income:.2f} <br/>
        Total Anomalies: {total_anomalies}
        """
        elements.append(Paragraph(summary_text, styles['Normal']))
        elements.append(Spacer(1, 0.5 * inch))
        
            # Monthly Chart
        monthly_spend = (
            df.groupby(['year','month'])['abs_amount']
            .sum()
            .reset_index()
        )

        monthly_spend['date'] = pd.to_datetime(
            monthly_spend[['year','month']].assign(day=1)
        )

        fig, ax = plt.subplots()
        ax.plot(monthly_spend['date'], monthly_spend['abs_amount'])
        ax.set_title("Monthly Spending")
        fig.savefig("monthly.png")
        plt.close(fig)

        elements.append(Image("monthly.png", width=5*inch, height=3*inch))
        elements.append(Spacer(1, 0.5 * inch))

        #Category chart
        total_spend = (
        df.groupby('Category')['abs_amount']
        .sum()
        .sort_values(ascending=False)
        .head(5)
        )

        fig, ax = plt.subplots()
        ax.bar(total_spend.index, total_spend.values)
        ax.set_title("Top Spending Categories")
        fig.savefig("category.png")
        plt.close(fig)

        elements.append(Image("category.png", width=5*inch, height=3*inch))
        elements.append(Spacer(1, 0.5 * inch))
        
        
        #Anomaly chart
        fig, ax = plt.subplots()
        ax.scatter(df['Date'], df['abs_amount'], alpha=0.6)
        ax.scatter(df[df['is_anomaly']]['Date'],
                df[df['is_anomaly']]['abs_amount'],
                color='red')
        ax.set_title("Anomaly Detection")
        fig.savefig("anomaly.png")
        plt.close(fig)

        elements.append(Image("anomaly.png", width=5*inch, height=3*inch))

        #pdf export block
        doc.build(elements)

        with open("finance_report.pdf", "rb") as f:
            st.download_button(
                label="Download PDF Report",
                data=f,
                file_name="Personal_Finance_Report.pdf",
                mime="application/pdf"
            )

    
    
    
    
    
    
    
    

    

    
    


    
