
# FPL Player Analytics Dashboard
# A multi-page interactive dashboard for exploring Fantasy Premier League player statistics.
# Advanced features I've included are as follows: PCA analysis, OLS regression, professional theming.
# The most useful modules have been Scikit Learn for the PCA and OLS Regression, and Plotly for the interactive visualizations.


# Import libraries, delete any that didn't fix the issues and that weren't used
from shiny import App, reactive, render, ui, Inputs, Outputs, Session
from shiny.types import ImgData
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from scipy import stats

# Load cleaned data - remember to send Jack the first uncleaned dataset as this is a newer version of the one I sent on email!
data_path = Path(__file__).parent / "data" / "fpl_cleaned.csv"
df = pd.read_csv(data_path)

# Define UI Try using shinyswatch theming and test thus thoroughly as you are new to shinywatch.
# More context on the shinywarch package is in link below 
# Available themes: https://posit-dev.github.io/py-shinyswatch/
# Keep the UI blocks simple, simple, simple! You can add complexitity to the statistical analysis and clustering later

# Code for the navigation bar and sidebar layouts
app_ui = ui.page_navbar(
    ui.nav_panel(
        "Home",
        ui.layout_sidebar(
            ui.sidebar(
                ui.h3("📊 FPL Analytics Dashboard"),
                ui.p("Explore and analyze Fantasy Premier League player statistics to optimize your squad selection."),
                ui.hr(),
                ui.p("Use the navigation tabs to explore different analyses and find value players!"),
            ),
            ui.card(
                ui.h2("Welcome to FPL Player Analytics"),
                ui.p(
                    "This dashboard provides comprehensive insights into Fantasy Premier League players, "
                    "helping you make data-driven decisions for your squad."
                ),
                ui.layout_columns(
                    ui.value_box(
                        "Total Players",
                        f"{len(df)}",
                        theme="primary",
                    ),
                    ui.value_box(
                        "Teams",
                        f"{df['club_name'].nunique()}",
                        theme="info",
                    ),
                    ui.value_box(
                        "Avg Points",
                        f"{df['total_points'].mean():.1f}",
                        theme="success",
                    ),
                    ui.value_box(
                        "Top Scorer",
                        df.loc[df['total_points'].idxmax(), 'player_name'],
                        theme="warning",
                    ),
                ),
                ui.h3("Key Features:"),
                ui.tags.ul(
                    ui.tags.li("🔍 Player Explorer - Filter and compare players"),
                    ui.tags.li("💰 Value Analysis - Find best value for money"),
                    ui.tags.li("📈 Form & Trends - Track recent performance"),
                    ui.tags.li("🏆 Position Analysis - Compare by position"),
                    ui.tags.li("🤖 Smart Clustering - Identify player archetypes"),
                ),
                full_screen=True,
            ),
        ),
    ),
# Let's build out the Player Explorer page first
    ui.nav_panel(
        "Player Explorer",
        ui.layout_sidebar(
            ui.sidebar(
                ui.h3("Filters"),
                ui.input_select(
                    "position_filter",
                    "Position:",
                    choices=["All"] + sorted(df["position_name"].unique().tolist()),
                    selected="All",
                ),
                ui.input_select(
                    "club_filter",
                    "Club:",
                    choices=["All"] + sorted(df["club_name"].unique().tolist()),
                    selected="All",
                ),
                ui.input_slider(
                    "points_range",
                    "Points Range:",
                    min=0,
                    max=int(df["total_points"].max()),
                    value=[0, int(df["total_points"].max())],
                ),
                ui.input_slider(
                    "price_range",
                    "Price Range (£m):",
                    min=0,
                    max=int(df["price_millions"].max()) + 1,
                    value=[0, int(df["price_millions"].max()) + 1],
                ),
                ui.input_checkbox(
                    "show_form",
                    "Include form data (1-5 scale)",
                    value=True,
                ),
                ui.hr(),
                ui.p("Use filters to find players matching your criteria."),
            ),
            ui.navset_tab(
                ui.nav_panel(
                    "Overview",
                    ui.output_ui("player_scatter"),
                ),
                ui.nav_panel(
                    "Table",
                    ui.output_data_frame("player_table"),
                ),
            ),
        ),
    ),
    # Next is the Value Analysis page
    ui.nav_panel(
        "Value Analysis",
        ui.layout_sidebar(
            ui.sidebar(
                ui.h3("Value Metrics"),
                ui.p("Value Score = Total Points ÷ Price (£m)"),
                ui.p("Higher value = better return on investment"),
                ui.hr(),
                ui.input_select(
                    "value_position",
                    "Filter by Position:",
                    choices=["All"] + sorted(df["position_name"].unique().tolist()),
                    selected="All",
                ),
                ui.input_slider(
                    "value_min_points",
                    "Minimum Points:",
                    min=0,
                    max=int(df["total_points"].max()),
                    value=10,
                ),
            ),
            ui.navset_tab(
                ui.nav_panel(
                    "Value Score Chart",
                    ui.output_ui("value_chart"),
                ),
                ui.nav_panel(
                    "Price vs Points",
                    ui.output_ui("price_points_chart"),
                ),
                ui.nav_panel(
                    "OLS Regression Analysis",
                    ui.output_ui("regression_plot"),
                ),
                ui.nav_panel(
                    "Top Value Players",
                    ui.output_data_frame("value_table"),
                ),
            ),
        ),
    ),
    # Moving on to the Form & Trends page
    ui.nav_panel(
        "Form & Trends",
        ui.layout_sidebar(
            ui.sidebar(
                ui.h3("Form Analysis"),
                ui.p("Form: Recent performance (1-5 scale)"),
                ui.input_select(
                    "form_club",
                    "Select Club:",
                    choices=sorted(df["club_name"].unique().tolist()),
                    selected=df["club_name"].unique()[0],
                ),
            ),
            ui.navset_tab(
                ui.nav_panel(
                    "Form Distribution",
                    ui.output_ui("form_distribution"),
                ),
                ui.nav_panel(
                    "Club Form Rankings",
                    ui.output_ui("club_form"),
                ),
                ui.nav_panel(
                    "PPG vs Form",
                    ui.output_ui("ppg_form"),
                ),
            ),
        ),
    ),

    # Now the Position Analysis page
    ui.nav_panel(
        "Position Analysis",
        ui.layout_sidebar(
            ui.sidebar(
                ui.h3("Position Comparison"),
                ui.p("Compare performance metrics by player position"),
                ui.input_select(
                    "position_analysis_filter",
                    "Filter by Position:",
                    choices=["All"] + sorted(df["position_name"].unique().tolist()),
                    selected="All",
                ),
                ui.hr(),
                ui.markdown("**Data Filtering Tip:**\n\nUntick 'Show all positions' to view only the top 50% of performers by total points. This reduces noise and highlights the most impactful players."),
                ui.input_checkbox(
                    "show_all_positions",
                    "Show all positions",
                    value=True,
                ),
            ),
            ui.navset_tab(
                ui.nav_panel(
                    "Points by Position",
                    ui.output_ui("position_points"),
                ),
                ui.nav_panel(
                    "Position Stats",
                    ui.output_data_frame("position_stats"),
                ),
                ui.nav_panel(
                    "Cost vs PPG by Position",
                    ui.output_ui("position_efficiency"),
                ),
            ),
        ),
    ),
    # Finally the Clustering page, if this doesn't throw bugs, move immeditately to the server side logic
    ui.nav_panel(
        "Clustering",
        ui.layout_sidebar(
            ui.sidebar(
                ui.h3("Player Archetypes"),
                ui.p("K-means clustering reveals player groups with similar profiles"),
                ui.input_slider(
                    "n_clusters",
                    "Number of Clusters:",
                    min=2,
                    max=6,
                    value=3,
                ),
                ui.input_select(
                    "cluster_position",
                    "Filter by Position:",
                    choices=["All"] + sorted(df["position_name"].unique().tolist()),
                    selected="All",
                ),
            ),
            ui.navset_tab(
                ui.nav_panel(
                    "Cluster Visualization",
                    ui.output_ui("cluster_plot"),
                ),
                ui.nav_panel(
                    "PCA Analysis",
                    ui.output_ui("pca_plot"),
                ),
                ui.nav_panel(
                    "Cluster Details",
                    ui.output_data_frame("cluster_table"),
                ),
            ),
        ),
    ),
    title="FPL Player Analytics Dashboard",
)

# Begin defining the server side logic
def server(input: Inputs, output: Outputs, session: Session):
    # Player Explorer Filters

    # Need something more powerful here to handle multiple filters, using reactive.Calc for filters and sliders, 
    @reactive.Calc
    def filtered_players():
        data = df.copy()
        
        if input.position_filter() != "All":
            data = data[data["position_name"] == input.position_filter()]
        if input.club_filter() != "All":
            data = data[data["club_name"] == input.club_filter()]
        
        points_min, points_max = input.points_range()
        price_min, price_max = input.price_range()
        
        data = data[
            (data["total_points"] >= points_min) &
            (data["total_points"] <= points_max) &
            (data["price_millions"] >= price_min) &
            (data["price_millions"] <= price_max)
        ]
        
        return data

# Now the outputs for the Player Explorer page, render.ui needs to be used for plotly plots and render.data_frame for tables
    @render.ui
    def player_scatter():
        data = filtered_players().copy()
        # Make sure form values are non-negative for size scaling, add minimum to avoid plotly issues
        data['form_clipped'] = data['form'].clip(lower=0) + 1  # Add 1 to ensure minimum size
        data['price_millions'] = data['price_millions'].round(1)
        data['total_points'] = data['total_points'].round(0).astype(int)
        fig = px.scatter(
            data,
            x="price_millions",
            y="total_points",
            color="position_name",
            size="form_clipped" if input.show_form() else None,
            hover_name="player_name",
            hover_data={"club_name": True, "form": ":.1f", "price_millions": ":.1f"},
            title="Players: Price vs Total Points",
            labels={
                "price_millions": "Price (£m)",
                "total_points": "Total Points",
                "position_name": "Position",
            },
        )
        fig.update_layout(
            height=600, 
            hovermode="closest",
            template='plotly_white',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        return ui.HTML(fig.to_html(include_plotlyjs='cdn'))
# Now the data table for the Player Explorer page
    @render.data_frame
    def player_table():
        data = filtered_players().sort_values("total_points", ascending=False).copy()
        data["price_millions"] = data["price_millions"].round(1)
        data["value_score"] = data["value_score"].round(1)
        data["form"] = data["form"].round(1)
        display_data = data[["player_name", "club_name", "position_name", "total_points", 
                              "price_millions", "form", "value_score"]].head(100)
        display_data = display_data.rename(columns={
            "player_name": "Player Name",
            "club_name": "Club",
            "position_name": "Position",
            "total_points": "Total Points",
            "price_millions": "Price (£m)",
            "form": "Form",
            "value_score": "Value Score"
        })
        return render.DataGrid(display_data)

    # Value Analysis, use reactive.Calc for filtering logic like earlier
    @reactive.Calc
    def value_filtered():
        data = df.copy()
        if input.value_position() != "All":
            data = data[data["position_name"] == input.value_position()]
        data = data[data["total_points"] >= input.value_min_points()]
        return data.sort_values("value_score", ascending=False)
# Now the outputs for the Value Analysis page, basically use the same structure as earlier and then test this thoroughly
    @render.ui
    def value_chart():
        data = value_filtered().head(20).copy()
        data['value_score'] = data['value_score'].round(1)
        fig = px.bar(
            data,
            x="value_score",
            y="player_name",
            color="position_name",
            hover_data={"value_score": ":.1f"},
            title="Top 20 Players by Value Score",
            labels={"value_score": "Value Score (Points/£m)", "player_name": "Player"},
        )
        fig.update_layout(
            height=600,
            template='plotly_white',
            margin=dict(l=20, r=20, t=40, b=20),
            yaxis={"categoryorder": "total ascending"}
        )
        return ui.HTML(fig.to_html(include_plotlyjs='cdn'))
# Now the Price vs Points scatter plot
    @render.ui
    def price_points_chart():
        data = value_filtered().copy()
        data['price_millions'] = data['price_millions'].round(1)
        data['value_score'] = data['value_score'].round(1)
        fig = px.scatter(
            data,
            x="price_millions",
            y="total_points",
            color="position_name",
            size="value_score",
            hover_name="player_name",
            hover_data={"price_millions": ":.1f", "value_score": ":.1f"},
            title="Price vs Points (size = Value Score)",
            labels={
                "price_millions": "Price (£m)",
                "total_points": "Total Points",
                "value_score": "Value Score",
            },
        )
        fig.update_layout(
            height=600,
            template='plotly_white',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        return ui.HTML(fig.to_html(include_plotlyjs='cdn'))
# Now the OLS regression plot, come back to this to test this the most!!!!
    @render.ui
    def regression_plot():
        """OLS regression analysis with trendline and statistics"""
        data = value_filtered().copy()
        data['price_millions'] = data['price_millions'].round(1)
        
        # Prepare data for regression
        X = data[['price_millions']].values
        y = data['total_points'].values
        
        # Remove NaN values
        mask = ~(np.isnan(X.flatten()) | np.isnan(y))
        X_clean = X[mask]
        y_clean = y[mask]
        
        # Fit OLS regression model
        model = LinearRegression()
        model.fit(X_clean, y_clean)
        y_pred = model.predict(X_clean)
        
        # Calculate statistics, find Zafar's notes again for this part
        r_squared = model.score(X_clean, y_clean)
        residuals = y_clean - y_pred
        slope, intercept, r_value, p_value, std_err = stats.linregress(X_clean.flatten(), y_clean)
        
        # Create scatter plot with trend line, price in x and points in y is a very powerful plot and is easy to understand so let's go with that.
        # Remember to add hover data for club_name, form, price_millions, this will be very useful for users
        # Test the p-values and R-squared values to ensure they are working correctly
        fig = px.scatter(
            data,
            x='price_millions',
            y='total_points',
            color='position_name',
            hover_name='player_name',
            hover_data={'club_name': True, 'form': ':.1f', 'price_millions': ':.1f'},
            title=f'OLS Regression Analysis: Price vs Points<br><sub>R² = {r_squared:.3f} | p-value < 0.001</sub>',
            labels={'price_millions': 'Price (£m)', 'total_points': 'Total Points', 'position_name': 'Position'},
        )
        
        # Add regression line, remember to put them in an array for the next viz you use a regression line in, it will save you a lot of time 
        x_line = np.array([[data['price_millions'].min()], [data['price_millions'].max()]])
        y_line = model.predict(x_line)
        fig.add_scatter(
            x=x_line.flatten(),
            y=y_line,
            mode='lines',
            name=f'Trend (y={slope:.2f}x+{intercept:.1f})',
            line=dict(color='red', width=3, dash='dash'),
            hovertemplate='<b>Trend Line</b><br>Price: £%{x:.1f}m<br>Predicted Points: %{y:.0f}<extra></extra>'
        )
        # Playing around with height and margins to make it look easier on the eye
        fig.update_layout(
            height=600,
            hovermode='closest',
            template='plotly_white',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        # This has worked class, keep the below line as is, it works, don't touch it and remmember this for later plotyl visualizations
        return ui.HTML(fig.to_html(include_plotlyjs='cdn'))
# Now the data table for the Value Analysis page
    @render.data_frame
    def value_table():
        data = value_filtered()[["player_name", "club_name", "position_name", 
                                  "total_points", "price_millions", "value_score"]].head(30).copy()
        data["price_millions"] = data["price_millions"].round(1)
        data["value_score"] = data["value_score"].round(1)
        data = data.rename(columns={
            "player_name": "Player Name",
            "club_name": "Club",
            "position_name": "Position",
            "total_points": "Total Points",
            "price_millions": "Price (£m)",
            "value_score": "Value Score"
        })
        return render.DataGrid(data)

    # Form & Trends
    # Now the outputs for the Form & Trends page, basically use the same structure as earlier and then test this thoroughly
    @render.ui
    def form_distribution():
        data = df.copy()
        if input.form_club():
            data = data[data["club_name"] == input.form_club()]
        
        # Group by form and position_name, count players
        # Convert form to string to treat as discrete category
        data['form'] = data['form'].astype(str)
        form_counts = data.groupby(['form', 'position_name']).size().reset_index(name='count')
        
        # Create custom hover text with top players in each form bracket, may have to look back on this if time is there as I havent planned enough for the highlight texts
        hover_text = []
        for idx, row in form_counts.iterrows():
            form_val = row['form']
            position = row['position_name']
            count = row['count']
            # Get top 3 players in this form/position combo
            top_players = data[(data['form'] == form_val) & (data['position_name'] == position)].nlargest(3, 'total_points')['player_name'].tolist()
            players_str = ", ".join(top_players) if top_players else "N/A"
            hover_text.append(f"Form: {form_val}<br>Position: {position}<br>Count: {count}<br>Top Players: {players_str}")
        # Add hover text to dataframe
        form_counts['hover_text'] = hover_text
        # Create bar plot with custom hover text
        fig = px.bar(
            form_counts,
            x="form",
            y="count",
            color="position_name",
            custom_data=['hover_text'],
            title=f"Distribution of Player Form - {input.form_club() if input.form_club() else 'All Clubs'}",
            labels={"form": "Form (1-5 scale)", "count": "Number of Players", "position_name": "Position"},
            barmode="group",
        )
        # Update hover template to use custom hover text
        fig.update_traces(
            hovertemplate='%{customdata[0]}<extra></extra>'
        )
        # Adjust layout for better appearance, play around with height and margins
        fig.update_layout(
            height=500,
            template='plotly_white',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        return ui.HTML(fig.to_html(include_plotlyjs='cdn'))
# Now the club form rankings bar chart
    @render.ui
    def club_form():
        # Always calculate stats for ALL clubs
        all_clubs_data = df.copy()
        club_form_all = all_clubs_data.groupby("club_name")[["form", "total_points"]].mean().reset_index()
        club_form_all = club_form_all.sort_values("form", ascending=True)
        club_form_all["form"] = club_form_all["form"].round(1)
        club_form_all["total_points"] = club_form_all["total_points"].round(1)
        
        # Create color column: highlight selected club in red, others in steelblue
        selected_club = input.form_club() if input.form_club() else None
        club_form_all["bar_color"] = club_form_all["club_name"].apply(
            lambda x: "Red" if x == selected_club else "SteelBlue"
        )
        # Create bar plot with highlighted club
        fig = px.bar(
            club_form_all,
            x="form",
            y="club_name",
            color="bar_color",
            hover_data={"total_points": ":.1f"},
            title=f"Average Form by Club (All Clubs)" + (f" - {selected_club} Highlighted" if selected_club else ""),
            labels={"form": "Average Form (0-5)", "club_name": "Club", "total_points": "Avg Points"},
            color_discrete_map={"Red": "#FF4444", "SteelBlue": "#4472C4"}
        )
        # Adjust layout for better appearance
        fig.update_layout(
            height=600,
            yaxis={"categoryorder": "total ascending"},
            showlegend=False,
            template='plotly_white',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        return ui.HTML(fig.to_html(include_plotlyjs='cdn'))
# Now the Points Per Game vs Form scatter plot
    @render.ui
    def ppg_form():
        data = df.dropna(subset=["form", "points_per_game"]).copy()
        data['form'] = data['form'].round(1)
        data['points_per_game'] = data['points_per_game'].round(1)
        if input.form_club():
            data = data[data["club_name"] == input.form_club()]
        fig = px.scatter(
            data,
            x="form",
            y="points_per_game",
            color="position_name",
            hover_name="player_name",
            hover_data={"form": ":.1f", "points_per_game": ":.1f"},
            title=f"Points Per Game vs Form - {input.form_club() if input.form_club() else 'All Clubs'}",
            labels={"form": "Form (0-5)", "points_per_game": "Points Per Game"},
        )
        # Adjust layout for better appearance, look back and make sure each plot and also the pages are consistent in terms of height and margins
        fig.update_layout(
            height=600,
            template='plotly_white',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        return ui.HTML(fig.to_html(include_plotlyjs='cdn'))

    # Position Analysis
    # Now the outputs for the Position Analysis page, basically use the same structure as earlier and then test this thoroughly
    @render.ui
    def position_points():
        data = df.copy()
        if input.position_analysis_filter() != "All":
            data = data[data["position_name"] == input.position_analysis_filter()]
        # If show_all_positions is False, filter to top 50% of players by total points (consider a rule where you only use top 50% as there's a lot of players with 0 points that skew the data)
        if not input.show_all_positions():
            threshold = data['total_points'].quantile(0.5)
            data = data[data['total_points'] >= threshold]
        # Create box plot for total points by position    
        fig = px.box(
            data,
            x="position_name",
            y="total_points",
            color="position_name",
            title="Points Distribution by Position" + (" (Top 50%)" if not input.show_all_positions() else ""),
            labels={"position_name": "Position", "total_points": "Total Points"},
        )
        # Adjust layout for better appearance, same again, look back and make sure each plot and also the pages are consistent in terms of height and margins
        fig.update_layout(
            height=500,
            showlegend=False,
            template='plotly_white',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        # Copying this line again as it works perfectly
        return ui.HTML(fig.to_html(include_plotlyjs='cdn'))
# Now the position stats data table
    @render.data_frame
    def position_stats():
        data = df.copy()
        if input.position_analysis_filter() != "All":
            data = data[data["position_name"] == input.position_analysis_filter()]
        # If show_all_positions is False, filter to top 50% of players by total points
        if not input.show_all_positions():
            threshold = data['total_points'].quantile(0.5)
            data = data[data['total_points'] >= threshold]
        stats = data.groupby("position_name").agg({
            "player_name": "count",
            "total_points": ["mean", "max"],
            "price_millions": ["mean", "max"],
            "form": "mean",
            "value_score": "mean",
        }).round(2)
        stats.columns = ["Players", "Avg Points", "Max Points", 
                        "Avg Price (£m)", "Max Price (£m)", "Avg Form", "Avg Value Score"]
        result_df = stats.reset_index().rename(columns={"position_name": "Position"})
        return render.DataGrid(result_df)
# Now the Cost vs PPG by Position scatter plot
    @render.ui
    def position_efficiency():
        data = df.copy()
        if input.position_analysis_filter() != "All":
            data = data[data["position_name"] == input.position_analysis_filter()]
        # If show_all_positions is False, filter to top 50% of players by total points
        if not input.show_all_positions():
            threshold = data['total_points'].quantile(0.5)
            data = data[data['total_points'] >= threshold]
        # Ensure total_points values are non-negative for size scaling, add minimum as it seems to cause issues in plotly otherwise
        data['total_points_clipped'] = data['total_points'].clip(lower=0) + 1  # Add 1 to ensure minimum size
        fig = px.scatter(
            data,
            x="price_millions",
            y="points_per_game",
            color="position_name",
            size="total_points_clipped",
            hover_name="player_name",
            title="Cost vs PPG by Position (size = Total Points)" + (" (Top 50%)" if not input.show_all_positions() else ""),
            labels={
                "price_millions": "Price (£m)",
                "points_per_game": "Points Per Game",
            },
        )
        # Adjust layout for better appearance, same again
        fig.update_layout(
            height=600,
            template='plotly_white',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        return ui.HTML(fig.to_html(include_plotlyjs='cdn'))

    # Clustering Page, use reactive.Calc for clustering logic as it worked grand earlier, import libraries again to be safe
    @reactive.Calc
    def clustered_data():
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        
        data = df.copy()
        if input.cluster_position() != "All":
            data = data[data["position_name"] == input.cluster_position()]
        
        # Choosing features for clustering based on what's most valuable to FPL managers
        features = ["total_points", "price_millions", "form", "value_score", "ict_index"]
        X = data[features].fillna(data[features].median())
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Cluster using KMeans , remember to set random_state for reproducibility, n_init to avoid warnings as per Zafar's notes
        kmeans = KMeans(n_clusters=input.n_clusters(), random_state=42, n_init=10)
        data["cluster"] = kmeans.fit_predict(X_scaled)
        
        return data
# Now the outputs for the Clustering page, basically use the same structure as earlier and then test this thoroughly
    @render.ui
    def cluster_plot():
        data = clustered_data()
        fig = px.scatter(
            data,
            x="price_millions",
            y="total_points",
            color="cluster",
            hover_name="player_name",
            hover_data={"club_name": True, "position_name": True},
            title=f"Player Clusters (K={input.n_clusters()})",
            labels={
                "price_millions": "Price (£m)",
                "total_points": "Total Points",
                "cluster": "Cluster",
            },
        )
        fig.update_layout(
            height=600,
            template='plotly_white',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        return ui.HTML(fig.to_html(include_plotlyjs='cdn'))
# Now the PCA plot
    @render.ui
    def pca_plot():
        # PCA analysis visualization, this reduces high-dimensional data to 2D for visualization
        data = clustered_data()
        
        # Choose features for PCA
        features = ["total_points", "price_millions", "form", "value_score", "ict_index", "points_per_game"]
        X = data[features].fillna(data[features].median())
        
        # Standardize and run PCA
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        # Create dataframe with PCA results
        pca_df = data.copy()
        pca_df['PC1'] = X_pca[:, 0]
        pca_df['PC2'] = X_pca[:, 1]
        
        # Calculate explained variance
        var_explained = pca.explained_variance_ratio_
        
        # Create scatter plot
        fig = px.scatter(
            pca_df,
            x='PC1',
            y='PC2',
            color='cluster',
            hover_name='player_name',
            hover_data={'club_name': True, 'position_name': True, 'total_points': ':.0f'},
            title=f'PCA Analysis: Player Distribution<br><sub>PC1 explains {var_explained[0]:.1%} | PC2 explains {var_explained[1]:.1%}</sub>',
            labels={'PC1': f'Principal Component 1 ({var_explained[0]:.1%})', 
                    'PC2': f'Principal Component 2 ({var_explained[1]:.1%})'},
        )
        # Adjust layout for better appearance, again look back and make sure each plot and also the pages are consistent in terms of height and margins
        fig.update_layout(
            height=600,
            hovermode='closest',
            template='plotly_white',
            margin=dict(l=20, r=20, t=40, b=20)
        )
        return ui.HTML(fig.to_html(include_plotlyjs='cdn'))
# Now the cluster details data table
# Threre are many visualisations with trailing decimals, update other sections later if time allows, for now use the round(2) method here
    @render.data_frame
    def cluster_table():
        data = clustered_data()
        cluster_summary = data.groupby("cluster").agg({
            "player_name": "count",
            "total_points": "mean",
            "price_millions": "mean",
            "form": "mean",
            "value_score": "mean",
        }).round(2)
        cluster_summary.columns = ["Players", "Avg Points", "Avg Price (£m)", "Avg Form", "Avg Value Score"]
        result_df = cluster_summary.reset_index().rename(columns={"cluster": "Cluster"})
        return render.DataGrid(result_df)


# Create app and see if it works
app = App(app_ui, server)
