import type { Metadata } from "next";
import Studio from "./studio";

export const metadata: Metadata = { title: "TaskMint Studio" };
export default function StudioPage() {
  return <Studio />;
}
