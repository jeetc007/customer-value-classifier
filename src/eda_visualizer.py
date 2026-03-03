import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

class EDAVisualizer:
    def __init__(self):
        self.colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
        
    def plot_spend_distribution(self, df):
        """1. Histogram: distribution of total customer spend"""
        fig = px.histogram(
            df, 
            x="TotalSpend", 
            color="CLV_Tier",
            title="Distribution of Total Customer Spend by CLV Tier",
            nbins=50,
            color_discrete_sequence=self.colors
        )
        fig.update_layout(
            xaxis_title="Total Spend ($)",
            yaxis_title="Number of Customers",
            hovermode='x unified'
        )
        return fig
    
    def plot_clv_map(self, df):
        """2. Scatter plot: frequency vs. monetary value (CLV map)"""
        fig = px.scatter(
            df,
            x="Frequency", 
            y="TotalSpend",
            size="AvgBasketSize",
            color="CLV_Tier",
            title="Customer Lifetime Value Map: Frequency vs. Monetary Value",
            hover_data=["Customer ID", "AvgBasketSize"],
            color_discrete_sequence=self.colors
        )
        fig.update_layout(
            xaxis_title="Order Frequency",
            yaxis_title="Total Spend ($)",
            hovermode='closest'
        )
        return fig
    
    def plot_tier_by_country(self, df):
        """3. Bar chart: CLV tier breakdown by country"""
        # Get top 10 countries by customer count
        top_countries = df['Country'].value_counts().head(10).index
        df_filtered = df[df['Country'].isin(top_countries)]
        
        tier_counts = pd.crosstab(df_filtered['Country'], df_filtered['CLV_Tier'])
        
        fig = go.Figure()
        for i, tier in enumerate(['Low', 'Medium', 'High', 'VIP']):
            if tier in tier_counts.columns:
                fig.add_trace(go.Bar(
                    name=tier,
                    x=tier_counts.index,
                    y=tier_counts[tier],
                    marker_color=self.colors[i]
                ))
        
        fig.update_layout(
            title="CLV Tier Distribution by Country (Top 10)",
            xaxis_title="Country",
            yaxis_title="Number of Customers",
            barmode='stack'
        )
        return fig
    
    def plot_basket_size_by_tier(self, df):
        """4. Box plot: average basket size by CLV tier"""
        fig = px.box(
            df,
            x="CLV_Tier",
            y="AvgBasketSize",
            title="Average Basket Size by CLV Tier",
            color="CLV_Tier",
            color_discrete_sequence=self.colors
        )
        fig.update_layout(
            xaxis_title="CLV Tier",
            yaxis_title="Average Basket Size ($)"
        )
        return fig
    
    def plot_top_vip_products(self, df, original_df):
        """5. Bar chart: top products purchased by VIP customers"""
        # Get VIP customers
        vip_customers = df[df['CLV_Tier'] == 'VIP']['Customer ID']
        
        # Filter original data for VIP purchases
        vip_purchases = original_df[original_df['Customer ID'].isin(vip_customers)]
        
        # Get top products
        top_products = vip_purchases.groupby('Description')['Quantity'].sum().nlargest(10)
        
        fig = px.bar(
            x=top_products.values,
            y=top_products.index,
            orientation='h',
            title="Top 10 Products Purchased by VIP Customers",
            color_discrete_sequence=[self.colors[3]]
        )
        fig.update_layout(
            xaxis_title="Total Quantity Purchased",
            yaxis_title="Product Description"
        )
        return fig
    
    def plot_cohort_analysis(self, df, original_df):
        """6. Line chart: CLV tier composition over time (cohort)"""
        # Extract month from invoice date
        original_df['InvoiceMonth'] = pd.to_datetime(original_df['InvoiceDate']).dt.to_period('M')
        
        # Merge with CLV tiers
        customer_tiers = df[['Customer ID', 'CLV_Tier']]
        monthly_data = original_df.merge(customer_tiers, on='Customer ID')
        
        # Calculate tier composition over time
        cohort_analysis = monthly_data.groupby(['InvoiceMonth', 'CLV_Tier'])['Customer ID'].nunique().unstack(fill_value=0)
        
        fig = go.Figure()
        for i, tier in enumerate(['Low', 'Medium', 'High', 'VIP']):
            if tier in cohort_analysis.columns:
                fig.add_trace(go.Scatter(
                    x=cohort_analysis.index.astype(str),
                    y=cohort_analysis[tier],
                    mode='lines+markers',
                    name=tier,
                    line=dict(color=self.colors[i])
                ))
        
        fig.update_layout(
            title="CLV Tier Composition Over Time",
            xaxis_title="Month",
            yaxis_title="Number of Customers"
        )
        return fig
    
    def plot_purchase_patterns(self, df, original_df):
        """7. Heatmap: purchase pattern by day of week per tier"""
        # Extract day of week
        original_df['DayOfWeek'] = pd.to_datetime(original_df['InvoiceDate']).dt.day_name()
        
        # Merge with CLV tiers
        customer_tiers = df[['Customer ID', 'CLV_Tier']]
        daily_data = original_df.merge(customer_tiers, on='Customer ID')
        
        # Calculate purchase patterns
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        purchase_patterns = daily_data.groupby(['CLV_Tier', 'DayOfWeek'])['Invoice'].nunique().unstack(fill_value=0)
        purchase_patterns = purchase_patterns.reindex(columns=day_order, fill_value=0)
        
        fig = px.imshow(
            purchase_patterns.values,
            x=day_order,
            y=['Low', 'Medium', 'High', 'VIP'],
            title="Purchase Patterns by Day of Week per CLV Tier",
            color_continuous_scale='Viridis'
        )
        fig.update_layout(
            xaxis_title="Day of Week",
            yaxis_title="CLV Tier"
        )
        return fig
    
    def generate_insights(self, df):
        """Generate insights from the data"""
        insights = []
        
        # Tier distribution
        tier_dist = df['CLV_Tier'].value_counts()
        insights.append(f"Customer Distribution: {tier_dist['VIP']} VIP ({tier_dist['VIP']/len(df)*100:.1f}%), "
                        f"{tier_dist['High']} High ({tier_dist['High']/len(df)*100:.1f}%), "
                        f"{tier_dist['Medium']} Medium ({tier_dist['Medium']/len(df)*100:.1f}%), "
                        f"{tier_dist['Low']} Low ({tier_dist['Low']/len(df)*100:.1f}%)")
        
        # Average metrics by tier
        tier_metrics = df.groupby('CLV_Tier')[['TotalSpend', 'Frequency', 'AvgBasketSize']].mean()
        insights.append(f"VIP customers spend ${tier_metrics.loc['VIP', 'TotalSpend']:.0f} on average, "
                        f"{tier_metrics.loc['VIP', 'TotalSpend']/tier_metrics.loc['Low', 'TotalSpend']:.1f}x more than Low tier")
        
        # Country analysis
        top_country = df.groupby('Country')['Customer ID'].nunique().idxmax()
        insights.append(f"United Kingdom has the most customers ({df[df['Country'] == top_country]['Customer ID'].nunique()} customers)")
        
        return insights
