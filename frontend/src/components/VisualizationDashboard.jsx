import React from 'react';
import {
    BarChart, Bar, PieChart, Pie, Cell, LineChart, Line,
    XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer
} from 'recharts';
import { parseISO, format } from 'date-fns'; // Library to handle date formatting

// --- Label Configuration ---
const LABELS_CONFIG = [
    { key: "toxic", label: "Toxic", color: "#FF0000" },
    { key: "spam", label: "Spam", color: "#FF9900" },
    { key: "positive", label: "Positive", color: "#00FF99" },
];

// Colors for Pie Chart (Negative, Neutral, Positive)
const SENTIMENT_COLORS = ['#FF6347', '#8884d8', '#90EE90']; // Tomato, Grey-Blue, Light Green

// --- Tooltip Formatter ---
const renderPercentTooltip = ({ active, payload, label }) => {
    if (active && payload && payload.length) {
        return (
            <div className="custom-tooltip">
                <p className="label">{`${label} : ${payload[0].value.toFixed(1)}%`}</p>
            </div>
        );
    }
    return null;
};

const renderSentimentTooltip = ({ active, payload, label }) => {
    if (active && payload && payload.length) {
        // Reformat date label if needed
        const dateLabel = format(new Date(label), 'MMM d, yyyy HH:mm');
        return (
            <div className="custom-tooltip">
                <p className="label">{`Time: ${dateLabel}`}</p>
                <p className="intro">{`Avg Sentiment: ${payload[0].value.toFixed(3)}`}</p>
            </div>
        );
    }
    return null;
};


// --- Visualization Dashboard Component ---
export default function VisualizationDashboard({ summaryData, commentsData }) {

    if (!summaryData || !commentsData) {
        return <div className="error-message">Missing data for visualizations.</div>;
    }

    // --- 1. Prepare data for Bar Chart (Model Categories) ---
    const barChartData = LABELS_CONFIG.map(config => ({
        name: config.label,
        percentage: summaryData[`${config.key}_percent`] ?? 0,
        color: config.color
    }));

    // --- 2. Prepare data for Pie Chart (TextBlob Sentiment Distribution) ---
    let negativeCount = 0;
    let neutralCount = 0;
    let positiveCount = 0;
    commentsData.forEach(comment => {
        const sentiment = comment.avg_sentiment_score; // Use the TextBlob score
        if (sentiment < -0.1) { // Thresholds can be adjusted
            negativeCount++;
        } else if (sentiment > 0.1) {
            positiveCount++;
        } else {
            neutralCount++;
        }
    });
    const totalComments = commentsData.length;
    const pieChartData = [
        { name: 'Negative', value: (negativeCount / totalComments) * 100 },
        { name: 'Neutral', value: (neutralCount / totalComments) * 100 },
        { name: 'Positive', value: (positiveCount / totalComments) * 100 },
    ].filter(entry => entry.value > 0); // Only show slices with value > 0

    // --- 3. Prepare data for Line Chart (Sentiment Over Time) ---
    const sentimentOverTimeData = commentsData
        // Ensure comments have valid date and sentiment
        .filter(comment => comment.publishedAt && typeof comment.avg_sentiment_score === 'number')
        // Parse dates and sort chronologically
        .map(comment => ({
            time: parseISO(comment.publishedAt).getTime(), // Convert to timestamp for sorting/plotting
            sentiment: comment.avg_sentiment_score
        }))
        .sort((a, b) => a.time - b.time);

    // Optional: Aggregate data into time bins (e.g., average per hour/day) if too many points
    // For simplicity, we'll plot individual points for now if data size is reasonable


    return (
        <div className="visualization-dashboard">

            {/* --- Section 1: Bar Chart (Model Categories) --- */}
            <div className="chart-section">
                <h4>Model Category Breakdown (%)</h4>
                <div className="chart-wrapper" style={{ width: '100%', height: 250 }}>
                    <ResponsiveContainer>
                        <BarChart data={barChartData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#333" />
                            <XAxis dataKey="name" tick={{ fill: '#aaa', fontSize: 12 }} />
                            <YAxis tick={{ fill: '#aaa', fontSize: 12 }} unit="%" domain={[0, 100]} />
                            <Tooltip content={renderPercentTooltip} cursor={{ fill: 'rgba(255, 255, 255, 0.1)' }} />
                            <Bar dataKey="percentage" name="Percentage" unit="%">
                                {barChartData.map((entry, index) => (
                                    <Cell key={`cell-${index}`} fill={entry.color} />
                                ))}
                            </Bar>
                        </BarChart>
                    </ResponsiveContainer>
                </div>
            </div>

            {/* --- Section 2: Pie Chart (TextBlob Sentiment Distribution) --- */}
            <div className="chart-section">
                <h4>Overall Sentiment Distribution (TextBlob)</h4>
                <div className="chart-wrapper" style={{ width: '100%', height: 250 }}>
                    <ResponsiveContainer>
                        <PieChart>
                            <Pie
                                data={pieChartData}
                                cx="50%" cy="50%" labelLine={false}
                                outerRadius={80} fill="#8884d8" dataKey="value" nameKey="name"
                            >
                                {pieChartData.map((entry, index) => (
                                    <Cell key={`cell-${index}`} fill={SENTIMENT_COLORS[index % SENTIMENT_COLORS.length]} />
                                ))}
                            </Pie>
                            <Tooltip content={renderPercentTooltip} />
                            <Legend wrapperStyle={{ fontSize: "12px" }} />
                        </PieChart>
                    </ResponsiveContainer>
                </div>
            </div>

            {/* --- Section 3: Line Chart (Sentiment Over Time) --- */}
            <div className="chart-section">
                <h4>Sentiment Trend Over Time (TextBlob)</h4>
                <div className="chart-wrapper" style={{ width: '100%', height: 250 }}>
                    <ResponsiveContainer>
                        <LineChart
                            data={sentimentOverTimeData}
                            margin={{ top: 5, right: 20, left: 0, bottom: 5 }}
                        >
                            <CartesianGrid strokeDasharray="3 3" stroke="#333" />
                            {/* Format X Axis ticks as dates */}
                            <XAxis
                                dataKey="time"
                                type="number" // Use number because dataKey is timestamp
                                domain={['dataMin', 'dataMax']} // Ensure full range is shown
                                tickFormatter={(unixTime) => format(new Date(unixTime), 'MM/dd HH:mm')} // Format timestamp to readable date/time
                                tick={{ fill: '#aaa', fontSize: 10 }}
                            />
                            <YAxis domain={[-1, 1]} tick={{ fill: '#aaa', fontSize: 12 }} /> {/* Sentiment ranges -1 to 1 */}
                            <Tooltip content={renderSentimentTooltip} />
                            <Line type="monotone" dataKey="sentiment" stroke="#8884d8" strokeWidth={2} dot={false} name="Avg Sentiment" />
                        </LineChart>
                    </ResponsiveContainer>
                </div>
            </div>

        </div>
    );
}
