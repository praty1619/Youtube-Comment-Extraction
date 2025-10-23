// src/App.jsx
import { motion } from "framer-motion";
import Dashboard from "./components/Dashboard";
import "./index.css";

export default function App() {
  return (
    <div className="app-container">
      {/* Layered animated waves */}
      <motion.div
        className="gradient-bg red-layer"
        animate={{
          backgroundPosition: ["0% 50%", "100% 50%", "0% 50%"],
        }}
        transition={{
          duration: 20,
          repeat: Infinity,
          ease: "linear",
        }}
      />
      <motion.div
        className="gradient-bg dark-layer"
        animate={{
          backgroundPosition: ["100% 50%", "0% 50%", "100% 50%"],
        }}
        transition={{
          duration: 25,
          repeat: Infinity,
          ease: "linear",
        }}
      />

      <div className="content">
        <Dashboard />
      </div>
    </div>
  );
}
