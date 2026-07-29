import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import plotly.graph_objects as go
import math

# Set page configuration
st.set_page_config(
    page_title="LTV Prediction Model",
    page_icon="📊",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
    .attribution-header {
        font-size: 1rem;
        margin-bottom: 0.5rem;
    }
    .attribution-text {
        color: var(--text-color);
        opacity: 0.65;
    }
    .attribution-header a {
        color: #1f77b4;
        text-decoration: none;
        font-weight: 600;
    }
    .attribution-header a:hover {
        text-decoration: underline;
    }
    .header-style {
        font-size: 2rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .subheader-style {
        font-size: 1.5rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .info-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #f0f2f6;
        margin-bottom: 1rem;
        color: #31333F; /* Ensuring contrast on light gray box */
    }
    /* Dark mode override for info-box text */
    @media (prefers-color-scheme: dark) {
        .info-box {
            background-color: #262730;
            color: #FAFAFA;
        }
    }
    .output-box {
        padding: 1rem;
        border-radius: 0.5rem;
        background-color: #e6f3ff;
        margin: 1rem 0;
        color: #31333F; /* Ensuring contrast on light blue box */
    }
    /* Dark mode override for output-box text */
    @media (prefers-color-scheme: dark) {
        .output-box {
            background-color: #1a2835;
            color: #FAFAFA;
        }
    }
</style>
""", unsafe_allow_html=True)

# Top attribution line
st.markdown(
    '<div class="attribution-header"><span class="attribution-text">Made by Christos Visvardis &nbsp;|&nbsp; </span><a href="https://visvardis.com/" target="_blank">visvardis.com ↗</a></div>', 
    unsafe_allow_html=True
)

# App title and description
st.markdown('<div class="header-style">Simple LTV Prediction Model</div>', unsafe_allow_html=True)

st.markdown('<div class="info-box">', unsafe_allow_html=True)
st.markdown("""
- Given some values like retention rates, the corresponding days, ARPDAU and the wanted day in the future for the LTV prediction to happen, this model can output future user lifetime revenues on a given day.
- Play around with some values to see what you need to achieve in order to get to a certain LTV of a user within a predefined timeframe.
- e.g. how needs your game to perform to achieve a LTV of 10 EUR within 120 days?
""")
st.markdown('</div>', unsafe_allow_html=True)

# Create the input form
st.markdown('<div class="subheader-style">Input Parameters</div>', unsafe_allow_html=True)

# Create a DataFrame to hold retention data points
retention_data = pd.DataFrame({
    'Day': [1, 7, 30],
    'Retention Rate': [0.40, 0.16, 0.08]
})

# Input for retention data
edited_retention = st.data_editor(
    retention_data,
    column_config={
        "Day": st.column_config.NumberColumn(
            "Days",
            help="Day number in user lifecycle",
            min_value=1,
            format="%d",
            step=1,
        ),
        "Retention Rate": st.column_config.NumberColumn(
            "Retention Rates",
            help="Retention rate as a decimal (e.g., 0.4 = 40%)",
            min_value=0.0,
            max_value=1.0,
            format="%.2f",
            step=0.01,
        ),
    },
    hide_index=True,
)

# Other input parameters
arpdau = st.number_input("ARPDAU (EUR)", min_value=0.0, value=0.5, format="%.2f", step=0.01)
predicted_day = st.number_input("Predicted Day", min_value=1, value=60, step=1)

# LTV prediction calculation function
def calculate_ltv(days, retention_rates, arpdau, predicted_day):
    """
    Calculate the LTV prediction using the power regression model:
    """
    try:
        # Filter out any rows with missing or zero values
        valid_indices = [i for i, (d, r) in enumerate(zip(days, retention_rates)) 
                        if d is not None and r is not None and d > 0 and r > 0]
        
        if len(valid_indices) < 2:
            return None, "Need at least 2 valid retention data points"
        
        days_filtered = [days[i] for i in valid_indices]
        rates_filtered = [retention_rates[i] for i in valid_indices]
        
        # Take natural log of days and retention rates
        ln_days = np.log(days_filtered)
        ln_rates = np.log(rates_filtered)
        
        # Linear regression on log-transformed data
        slope, intercept, r_value, p_value, std_err = stats.linregress(ln_days, ln_rates)
        
        # Calculate LTV using the provided formula
        ltv = (sum(np.exp(intercept) * (np.arange(1, predicted_day + 1) ** slope)) + 1) * arpdau
        
        return ltv, None
    except Exception as e:
        return None, f"Error in calculation: {str(e)}"

# Calculate the LTV and derived metrics when all inputs are provided
st.subheader("LTV Prediction Results")

# Extract retention data
days = edited_retention['Day'].tolist()
retention_rates = edited_retention['Retention Rate'].tolist()

# Calculate LTV
ltv, error = calculate_ltv(days, retention_rates, arpdau, predicted_day)

if error:
    st.error(f"Calculation Error: {error}")
    ltv = 0

# Format and display the results
st.markdown('<div class="output-box">', unsafe_allow_html=True)
st.metric("LTV Prediction (EUR)", f"{ltv:.4f}" if ltv is not None else "N/A")

# Calculate ROAS and ROI
cpi = st.number_input("CPI ($)", min_value=0.0, value=1.0, format="%.2f", step=0.01)
if ltv is not None and cpi > 0:
    roas = ltv / cpi
    roi = (ltv - cpi) / cpi
    st.metric("ROAS", f"{roas:.4f}" if ltv is not None else "N/A")
    st.metric("ROI", f"{roi:.4f}" if ltv is not None else "N/A")
else:
    st.metric("ROAS", "N/A")
    st.metric("ROI", "N/A")
st.markdown('</div>', unsafe_allow_html=True)

# Display the retention curve chart using Plotly
st.subheader("Retention Curve Visualization")

# Prepare data for Plotly
fig = go.Figure()

# Add scatter points for actual retention rates
fig.add_trace(go.Scatter(
    x=days,
    y=retention_rates,
    mode='markers+lines',
    name='Input Retention Points',
    marker=dict(size=10, color='blue'),
    text=[f'Day: {day}<br>Retention Rate: {rate:.2%}' for day, rate in zip(days, retention_rates)],
    hoverinfo='text'
))

# Plot fitted retention curve if we have valid LTV
if ltv is not None and error is None:
    # Extract regression parameters
    valid_indices = [i for i, (d, r) in enumerate(zip(days, retention_rates)) 
                    if d is not None and r is not None and d > 0 and r > 0]
    
    days_filtered = [days[i] for i in valid_indices]
    rates_filtered = [retention_rates[i] for i in valid_indices]
    
    ln_days = np.log(days_filtered)
    ln_rates = np.log(rates_filtered)
    
    slope, intercept, _, _, _ = stats.linregress(ln_days, ln_rates)
    
    # Generate x values for smooth curve
    x_smooth = np.linspace(1, max(predicted_day, max(days)), 100)
    y_smooth = [math.exp(intercept) * (x ** slope) for x in x_smooth]
    
    # Add fitted curve to the plot
    fig.add_trace(go.Scatter(
        x=x_smooth,
        y=y_smooth,
        mode='lines',
        name=f'Fitted Power Curve (y = {math.exp(intercept):.4f} * x^{slope:.4f})',
        line=dict(color='red'),
        hoverinfo='none'
    ))

    # Mark the predicted day
    if predicted_day <= max(x_smooth):
        predicted_retention = math.exp(intercept) * (predicted_day ** slope)
        fig.add_trace(go.Scatter(
            x=[predicted_day],
            y=[predicted_retention],
            mode='markers',
            name=f'Predicted Day ({predicted_day})',
            marker=dict(size=10, color='green'),
            text=[f'Predicted Day: {predicted_day}<br>Predicted Retention: {predicted_retention:.2%}'],
            hoverinfo='text'
        ))

# Update layout
fig.update_layout(
    title='Retention Curve Analysis',
    xaxis_title='Day',
    yaxis_title='Retention Rate',
    showlegend=True,
    hovermode='closest'
)

# Display the plot
st.plotly_chart(fig)

# Formula explanation
st.markdown('<div class="subheader-style">Formula Explanations</div>', unsafe_allow_html=True)
st.markdown('<div class="info-box">', unsafe_allow_html=True)
st.markdown("""
**LTV Formula:**  
The LTV calculation uses a power function fitted to the retention data points, then sums up the projected revenue for each day up to the prediction day.

**ROAS Formula:**  
ROAS (Return On Ad Spend) = (Revenue / Spending) × 100

**ROI Formula:**  
ROI (Return On Investment) = ((Revenue - Spending) / Spending) × 100
""")
st.markdown('</div>', unsafe_allow_html=True)

# Add sensitivity analysis section
st.markdown('<div class="subheader-style">LTV Sensitivity Analysis</div>', unsafe_allow_html=True)

# Create parameters for sensitivity analysis
st.markdown("Analyze how LTV changes when varying a parameter while keeping others constant:")

sensitivity_param = st.selectbox(
    "Select parameter to vary:",
    ["ARPDAU", "Day 1 Retention", "Day 7 Retention", "Day 30 Retention"]
)

# Sensitivity analysis logic
if sensitivity_param == "ARPDAU":
    arpdau_range = st.slider("ARPDAU Range (EUR)", 0.0, 5.0, (0.5, 2.0), 0.1)
    sensitivity_results = []
    
    # Calculate LTV for each ARPDAU value in the range
    for arpdau_value in np.arange(arpdau_range[0], arpdau_range[1] + 0.01, 0.1):
        ltv_value, _ = calculate_ltv(days, retention_rates, arpdau_value, predicted_day)
        sensitivity_results.append((arpdau_value, ltv_value))
    
    # Create a DataFrame for results
    results_df = pd.DataFrame(sensitivity_results, columns=["ARPDAU", "LTV"])
    
    # Plotting the results
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=results_df["ARPDAU"],
        y=results_df["LTV"],
        mode='lines+markers',
        name='LTV',
        line=dict(color='blue'),
        hoverinfo='text',
        text=[f'ARPDAU: ${row[0]:.2f}<br>LTV: ${row[1]:.2f}' for row in results_df.itertuples(index=False)]
    ))
    
    # Optional: Add confidence intervals or high/low scenario bands
    # Here we can simulate high and low scenarios based on some assumptions
    high_scenario = results_df["LTV"] * 1.1  # 10% higher
    low_scenario = results_df["LTV"] * 0.9   # 10% lower
    
    fig.add_trace(go.Scatter(
        x=results_df["ARPDAU"],
        y=high_scenario,
        mode='lines',
        name='High Scenario',
        line=dict(color='lightblue', dash='dash'),
        hoverinfo='none'
    ))
    
    fig.add_trace(go.Scatter(
        x=results_df["ARPDAU"],
        y=low_scenario,
        mode='lines',
        name='Low Scenario',
        line=dict(color='lightcoral', dash='dash'),
        hoverinfo='none'
    ))

    # Update layout
    fig.update_layout(
        title='Sensitivity Analysis: LTV vs. ARPDAU',
        xaxis_title='Avg Revenue/User/Day (EUR)',
        yaxis_title='LTV (EUR)',
        showlegend=True,
        hovermode='closest'
    )
    
    st.plotly_chart(fig)

elif sensitivity_param in ["Day 1 Retention", "Day 7 Retention", "Day 30 Retention"]:
    retention_index = {"Day 1 Retention": 0, "Day 7 Retention": 1, "Day 30 Retention": 2}[sensitivity_param]
    retention_range = st.slider("Retention Rate Range", 0.0, 1.0, (0.0, 1.0), 0.01)
    
    # Calculate LTV for varying retention rates
    sensitivity_results = []
    for retention_value in np.arange(retention_range[0], retention_range[1] + 0.01, 0.01):
        edited_retention.iloc[retention_index, 1] = retention_value  # Update the DataFrame
        ltv_value, _ = calculate_ltv(days, edited_retention['Retention Rate'].tolist(), arpdau, predicted_day)
        sensitivity_results.append((retention_value, ltv_value))
    
    # Create a DataFrame for results
    results_df = pd.DataFrame(sensitivity_results, columns=[sensitivity_param, "LTV"])
    
    # Plotting the results
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=results_df[sensitivity_param],
        y=results_df["LTV"],
        mode='lines+markers',
        name='LTV',
        line=dict(color='blue'),
        hoverinfo='text',
        text=[f'{sensitivity_param}: {row[0]:.2f}<br>LTV: ${row[1]:.2f}' for row in results_df.itertuples(index=False)]
    ))

    # Update layout
    fig.update_layout(
        title=f'Sensitivity Analysis: LTV vs. {sensitivity_param}',
        xaxis_title=sensitivity_param,
        yaxis_title='LTV (EUR)',
        showlegend=True,
        hovermode='closest'
    )
    
    st.plotly_chart(fig)
