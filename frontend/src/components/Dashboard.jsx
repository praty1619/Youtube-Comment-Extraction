import { useState } from "react";
import axios from "axios";
import { motion } from "framer-motion";
// Make sure this import path is correct for your project structure
import Result from "./result"; 

// This function extracts the ID from any YouTube URL
function extractVideoId(url) {
    if (!url) return null;
    const patterns = [
        /(?:v=|youtu\.be\/)([A-Za-z0-9_-]{11})/, // Matches ?v=VIDEO_ID and youtu.be/VIDEO_ID
        /shorts\/([A-Za-z0-9_-]{11})/             // Matches shorts/VIDEO_ID
    ];

    for (const pattern of patterns) {
        const match = url.match(pattern);
        if (match) {
            return match[1]; // Return the first captured group (the ID)
        }
    }
    // Fallback if the user just pasted an ID
    if (url.trim().length === 11) {
        return url.trim();
    }
    return null; // No match found
}


// Animation variants for the container and its children
const containerVariants = {
    hidden: { opacity: 0, y: 50 },
    visible: {
        opacity: 1,
        y: 0,
        transition: {
            duration: 0.6,
            staggerChildren: 0.2 // This makes children animate in one by one
        }
    }
};

const itemVariants = {
    hidden: { opacity: 0, y: 20 },
    visible: { opacity: 1, y: 0, transition: { duration: 0.5 } }
};

export default function Dashboard() {
    const [url, setUrl] = useState("");
    const [loading, setLoading] = useState(false);
    const [data, setData] = useState(null);

    const handleAnalyze = async () => {
        if (!url) return alert("Please paste a YouTube video link");

        // 1. Extract the ID from the URL before sending
        const videoId = extractVideoId(url);

        if (!videoId) {
            // 2. Handle invalid URLs
            return alert("Invalid YouTube URL. Could not find a Video ID.");
        }

        setLoading(true);
        setData(null); // Clear previous results
        try {
            // 3. Send 'videoId' in the request body, as your backend expects
            const res = await axios.post("http://localhost:5000/analyze", { videoId });
            setData(res.data);
        } catch (err) {
            console.error(err);
            alert("Error analyzing video");
        } finally {
            setLoading(false);
        }
    };

    return (
        // Use variants for the main container
        <motion.div
            className="dashboard-container" // Matched CSS
            variants={containerVariants}
            initial="hidden"
            animate="visible"
        >
            {/* Child items use 'itemVariants' */}
            <motion.h1 className="dashboard-title" variants={itemVariants}>
                YouTube <span>Comment Analyzer</span>
            </motion.h1>

            <motion.p className="subtitle" variants={itemVariants}>
                Analyze comments for toxicity, spam, and sentiment
            </motion.p>

            <motion.div className="input-container" variants={itemVariants}>
                <input
                    type="text"
                    placeholder="Paste YouTube video link..."
                    value={url}
                    onChange={(e) => setUrl(e.target.value)}
                    disabled={loading}
                />
                <motion.button
                    className="analyze-btn"
                    whileHover={{ scale: 1.05 }}
                    whileTap={{ scale: 0.98 }}
                    onClick={handleAnalyze}
                    disabled={loading}
                >
                    {loading ? "Analyzing..." : "Analyze"}
                </motion.button>
            </motion.div>

            {data && <Result data={data} />}
        </motion.div>
    );
}
