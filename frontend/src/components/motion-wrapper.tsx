"use client";

import { motion, Variants } from "framer-motion";
import { ReactNode } from "react";

// Page transition variants
const pageVariants: Variants = {
  initial: {
    opacity: 0,
    y: 20,
  },
  enter: {
    opacity: 1,
    y: 0,
    transition: {
      duration: 0.4,
      ease: [0.25, 0.46, 0.45, 0.94],
      when: "beforeChildren",
      staggerChildren: 0.1,
    },
  },
};

interface MotionWrapperProps {
  children: ReactNode;
  className?: string;
}

/**
 * Page transition wrapper using Framer Motion.
 * Wraps page content with smooth entrance/exit animations.
 */
export function MotionWrapper({
  children,
  className,
}: MotionWrapperProps) {
  return (
    <motion.div
      initial="initial"
      animate="enter"
      variants={pageVariants}
      className={className}
      style={{ willChange: "opacity, transform" }}
    >
      {children}
    </motion.div>
  );
}
