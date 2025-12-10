# Sample implementation for African Mobile Money Dataset
def engineer_african_mobile_features(df):
    """Engineer features specific to African mobile money context"""
    
    # 1. Transaction pattern features accounting for African pay cycles
    df['days_since_salary'] = (df['date'] - df['salary_date']).dt.days
    df['is_month_end'] = df['days_since_salary'].between(25, 30).astype(int)
    
    # 2. Informal economy indicators
    df['small_transaction_frequency'] = df['transactions_under_10USD'].rolling(7).mean()
    df['airtime_purchase_ratio'] = df['airtime_purchases'] / df['total_transactions']
    
    # 3. Rural-urban continuum features
    df['infrastructure_score'] = (
        df['mobile_signal_strength'] * 0.4 +
        df['electricity_availability'] * 0.3 +
        df['agent_proximity_km'] * 0.3  # Distance to mobile money agent
    )
    
    # 4. Seasonal agricultural features
    df['planting_season'] = df['region'].map(get_african_planting_seasons)
    df['harvest_cashflow'] = df['is_harvest_month'] * df['expected_yield']
    
    # 5. Social network features (important in collectivist cultures)
    df['network_transaction_ratio'] = (
        df['transactions_to_contacts'] / df['total_transactions']
    )
    df['family_support_indicator'] = df['transactions_to_family'].rolling(30).sum()
    
    return df