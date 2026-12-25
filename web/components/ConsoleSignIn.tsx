"use client";

import { useState } from "react";

import { signIn } from "@/lib/api";

/** Asks for the console token once; the server answers with a session cookie. */
export default function ConsoleSignIn({ onSignedIn }: { onSignedIn: () => void }) {
  const [token, setToken] = useState("");
  const [refused, setRefused] = useState(false);

  return (
    <form
      onSubmit={async (e) => {
        e.preventDefault();
        const accepted = await signIn(token).catch(() => false);
        setRefused(!accepted);
        if (accepted) {
          setToken("");
          onSignedIn();
        }
      }}
      style={{ display: "flex", gap: 8, marginBottom: 16, alignItems: "center" }}
    >
      <label htmlFor="console-token">Console token</label>
      <input
        id="console-token"
        type="password"
        autoComplete="off"
        value={token}
        onChange={(e) => setToken(e.target.value)}
        style={{ flex: 1, padding: "8px 12px", border: "1px solid #cbd5e1", borderRadius: 6 }}
      />
      <button type="submit" disabled={!token}>
        Sign in
      </button>
      {refused && <span role="alert">The console did not accept this token.</span>}
    </form>
  );
}
