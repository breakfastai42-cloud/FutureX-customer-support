import { config } from "dotenv";
import { readFile } from "node:fs/promises";
import { Client } from "@neondatabase/serverless";

config({ path: ".env.local" });
const connectionString = process.env.DATABASE_URL;
if (!connectionString) throw new Error("DATABASE_URL is required to initialize Neon");

const schema = await readFile(new URL("../schema.sql", import.meta.url), "utf8");
const client = new Client({ connectionString });
try {
  await client.connect();
  for (const statement of schema.split(";").map((item) => item.trim()).filter(Boolean)) {
    await client.query(statement);
  }
  console.log("Neon analytics schema initialized.");
} finally {
  await client.end();
}
