import { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import VisualizationDashboard from './VisualizationDashboard';

// --- Animation Variants (Keep as is) ---
const containerVariants = { hidden: { opacity: 0, scale: 0.95 }, visible: { opacity: 1, scale: 1, transition: { duration: 0.5, staggerChildren: 0.1 } } };
const itemVariants = { hidden: { opacity: 0, y: 20 }, visible: { opacity: 1, y: 0 } };
const modalBackdropVariants = { hidden: { opacity: 0 }, visible: { opacity: 1 } };
const modalContentVariants = { hidden: { opacity: 0, y: -50 }, visible: { opacity: 1, y: 0 } };

// --- Helper Functions (Keep as is) ---
const formatLabel = (comment) => {
    if (comment.toxic) return "Toxic";
    if (comment.spam) return "Spam";
    if (comment.positive) return "Positive";
    return "Neutral";
};
const getLabelClass = (comment) => {
    if (comment.toxic) return "toxic";
    if (comment.spam) return "spam";
    if (comment.positive) return "positive";
    return "";
};

// --- Label Configuration (Can be kept here or moved to a shared file) ---
const LABELS_CONFIG = [
    { key: "toxic", label: "Toxic", color: "#FF0000" },
    { key: "spam", label: "Spam", color: "#FF9900" },
    { key: "positive", label: "Positive", color: "#00FF99" },
];

// --- Main Component ---
export default function Result({ data }) {
    const [isCommentsModalOpen, setIsCommentsModalOpen] = useState(false);
    const [isMetricsModalOpen, setIsMetricsModalOpen] = useState(false);
    // --- Renamed state for clarity ---
    const [isVizModalOpen, setIsVizModalOpen] = useState(false);

    // --- Data Safety Checks (Keep as is) ---
    if (!data || !data.summary || !data.comments || !data.metrics) { // Removed most_liked_comment check as it's optional
        console.error("Data structure is incorrect or missing essential keys", data);
        if (!data) return <div className="error-message">Waiting for analysis results...</div>;
        return <div className="error-message">Error: Essential analysis results missing from server (summary, comments, or metrics).</div>;
    }

    // --- Destructure Data (Keep as is) ---
    const { avg_sentiment } = data.summary;
    const { comments, most_liked_comment = null } = data; // Default most_liked_comment to null
    const { metrics } = data;

    return (
        <motion.div
            className="results"
            variants={containerVariants}
            initial="hidden"
            animate="visible"
        >
            <h2 className="results-title">Analysis Results</h2>

            {/* --- Main Stat Cards --- */}
            <motion.div className="stats" variants={itemVariants}>
                {LABELS_CONFIG.map((stat) => (
                    <motion.div key={stat.key} className="stat-card" whileHover={{ scale: 1.05 }} style={{ borderBottom: `4px solid ${stat.color}` }}>
                        <h3>{stat.label}</h3>
                        <p>{typeof data.summary?.[`${stat.key}_percent`] === 'number' ? data.summary[`${stat.key}_percent`].toFixed(1) : '0.0'}%</p>
                    </motion.div>
                ))}
                <motion.div className="stat-card" whileHover={{ scale: 1.05 }} style={{ borderBottom: `4px solid #4d94ff` }}>
                    <h3>Avg. Sentiment</h3>
                    <p>{typeof avg_sentiment === 'number' ? avg_sentiment.toFixed(2) : 'N/A'}</p>
                </motion.div>
            </motion.div>

            {/* --- Most Liked Comment --- */}
            {most_liked_comment && (
                <motion.div className="top-comment-section" variants={itemVariants}>
                    <h3>⭐ Top Comment ({most_liked_comment.likes ?? 0} Likes)</h3>
                    <p className="comment-text">"{most_liked_comment.clean || most_liked_comment.text || 'Comment text unavailable'}"</p>
                    <p className="comment-author">- {most_liked_comment.author || 'Anonymous'}</p>
                </motion.div>
            )}


            {/* --- Modal Buttons --- */}
            <motion.div className="modal-button-group" variants={itemVariants}>
                <motion.button className="modal-button" onClick={() => setIsCommentsModalOpen(true)} whileHover={{ scale: 1.05 }} whileTap={{ scale: 0.98 }}>
                    View Sample Comments
                </motion.button>
                <motion.button className="modal-button modal-button-alt" onClick={() => setIsMetricsModalOpen(true)} whileHover={{ scale: 1.05 }} whileTap={{ scale: 0.98 }}>
                    View Performance Details
                </motion.button>
                <motion.button
                    className="modal-button modal-button-chart"
                    onClick={() => setIsVizModalOpen(true)} // Open Viz modal
                    whileHover={{ scale: 1.05 }}
                    whileTap={{ scale: 0.98 }}
                >
                    View Visualizations {/* Changed Text */}
                </motion.button>
            </motion.div>

            {/* --- Modals --- */}
            <AnimatePresence>
                {isCommentsModalOpen && (
                    <Modal onClose={() => setIsCommentsModalOpen(false)}>
                        <h2 className="modal-title">Sample Comments</h2>
                        <div className="comments-list">
                            {comments && comments.length > 0 ? (
                                comments.slice(0, 10).map((c, i) => (
                                    <motion.div
                                        key={i}
                                        className={`comment ${getLabelClass(c)}`}
                                        initial={{ opacity: 0, y: 10 }}
                                        animate={{ opacity: 1, y: 0 }}
                                        transition={{ delay: 0.1 * i }}
                                    >
                                        <p className="comment-text">"{c.clean || c.text}"</p>
                                        <span className="comment-label">{formatLabel(c)}</span>
                                    </motion.div>
                                ))
                            ) : (
                                <p>No comments found for this video.</p>
                            )}
                        </div>
                    </Modal>
                )}


                {/* Metrics Modal (Keep as is) */}
                {isMetricsModalOpen && (
                    <Modal onClose={() => setIsMetricsModalOpen(false)}>
                        <h2 className="modal-title">Model Performance</h2>
                        <div className="modal-section">
                            <p className="modal-subtitle">Model performance calculated on the test dataset.</p>
                            <div className="metrics-grid evaluation-grid">
                                {metrics && Object.entries(metrics).map(([labelName, values]) => (
                                    <div key={labelName} className="metric-category evaluation-category">
                                        <h4 className={`metric-label-${labelName}`}>{labelName.toUpperCase()}</h4>
                                        <div className="metric-item"><strong>Accuracy:</strong> <span>{values?.accuracy?.toFixed(1) ?? 'N/A'}%</span></div>
                                        <div className="metric-item"><strong>Precision:</strong> <span>{values?.precision?.toFixed(1) ?? 'N/A'}%</span></div>
                                        <div className="metric-item"><strong>Recall:</strong> <span>{values?.recall?.toFixed(1) ?? 'N/A'}%</span></div>
                                        <div className="metric-item"><strong>F1-Score:</strong> <span>{values?.f1_score?.toFixed(1) ?? 'N/A'}%</span></div>
                                        <div className="metric-item"><strong>Specificity:</strong> <span>{values?.specificity?.toFixed(1) ?? 'N/A'}%</span></div>
                                    </div>
                                ))}
                            </div>
                        </div>
                    </Modal>
                )}


                {/* --- !! UPDATED: Visualization Modal !! --- */}
                {isVizModalOpen && (
                    <Modal onClose={() => setIsVizModalOpen(false)}>
                        <h2 className="modal-title">Visualizations</h2>
                        {/* Render the new component, passing the required data */}
                        <VisualizationDashboard
                            summaryData={data.summary}
                            commentsData={data.comments} // Pass comments if needed for future charts
                        />
                    </Modal>
                )}
            </AnimatePresence>
        </motion.div>
    );
}

// --- Reusable Modal Component (Keep as is) ---
function Modal({ children, onClose }) {
    return (
        <motion.div className="modal-backdrop" variants={modalBackdropVariants} initial="hidden" animate="visible" exit="hidden" onClick={onClose}>
            <motion.div className="modal-content" variants={modalContentVariants} onClick={(e) => e.stopPropagation()}>
                <button className="modal-close-btn" onClick={onClose}>&times;</button>
                {children}
            </motion.div>
        </motion.div>
    );
}

