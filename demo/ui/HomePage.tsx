// Replaces Catanatron's ui/src/pages/HomePage.tsx (copied in by demo/setup_ui.sh): pick who sits in each of the
// 4 seats, then start. Map, points to win, discard limit and robber are fixed to our agent's training rules.
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Alert, Button, MenuItem, Select } from "@mui/material";
import { GridLoader } from "react-spinners";
import {
  createGame,
  getPlayers,
  type PlayerEntry,
  type PlayerKey,
} from "../utils/apiClient";

import "./HomePage.scss";

const PLAYER_COLORS = ["RED", "BLUE", "ORANGE", "WHITE"] as const;
const SEAT_ORDER: PlayerKey[] = ["RL_AGENT", "HUMAN", "F", "W", "VP"]; // dropdown order
const TRAINING_RULES = { mapTemplate: "BASE", vpsToWin: 8, discardLimit: 7, friendlyRobber: false } as const;
const ITEM_FONT = "clamp(0.95rem, 1.15vw, 1.3rem)";
// About 60% of the window wide (full width on small screens), with text and controls scaled to match.
const SIZE_CSS = `
.home-page.demo .home-page__inner { width: min(100%, max(60vw, 680px)); }
.home-page.demo .logo { font-size: clamp(2.4rem, 4.5vw, 4.2rem); }
.home-page.demo .setup-card { padding: clamp(20px, 2.6vw, 44px); }
.home-page.demo .setup-note { font-size: clamp(0.75rem, 1vw, 1.05rem); margin-bottom: clamp(14px, 1.6vw, 26px); }
.home-page.demo .players-list { display: grid; gap: clamp(8px, 1.3vw, 20px); }
.home-page.demo .player-row { grid-template-columns: clamp(96px, 9vw, 170px) minmax(0, 1fr); gap: clamp(10px, 1.3vw, 22px); }
.home-page.demo .player-label { font-size: clamp(0.9rem, 1.15vw, 1.3rem); }
.home-page.demo .player-color-chip { font-size: clamp(0.65rem, 0.8vw, 0.95rem); }
.home-page.demo .MuiSelect-select { font-size: ${ITEM_FONT}; padding-top: clamp(8.5px, 0.95vw, 15px); padding-bottom: clamp(8.5px, 0.95vw, 15px); }
.home-page.demo .start-btn { height: clamp(40px, 4.2vw, 64px); font-size: clamp(0.9rem, 1.15vw, 1.3rem); }
`;

export default function HomePage() {
  const [loading, setLoading] = useState(false);
  const [players, setPlayers] = useState<PlayerKey[]>(["HUMAN", "RL_AGENT", "F", "F"]);
  const [available, setAvailable] = useState<PlayerEntry[]>([]);
  const navigate = useNavigate();

  useEffect(() => {
    getPlayers()
      .then((entries) =>
        setAvailable(
          [...entries].sort((a, b) => SEAT_ORDER.indexOf(a.key) - SEAT_ORDER.indexOf(b.key))
        )
      )
      .catch(() => setAvailable([]));
  }, []);

  const humanKeys = useMemo(
    () => new Set(available.filter((entry) => !entry.is_bot).map((entry) => entry.key)),
    [available]
  );
  const humanCount = players.filter((key) => humanKeys.has(key)).length;

  const setSeat = (index: number, value: PlayerKey) =>
    setPlayers((current) => current.map((player, i) => (i === index ? value : player)));

  const start = async () => {
    setLoading(true);
    const gameId = await createGame({ players, ...TRAINING_RULES });
    setLoading(false);
    navigate("/games/" + gameId);
  };

  return (
    <div className="home-page demo">
      <style>{SIZE_CSS}</style>
      <div className="home-page__inner">
        <h1 className="logo">Catanatron</h1>
        {!loading ? (
          <div className="setup-card">
            <p className="setup-note">First to 8 points wins. No development cards.</p>
            {humanCount > 1 && (
              <Alert severity="error" className="players-alert">
                Only one seat can be Human.
              </Alert>
            )}
            <div className="players-list">
              {players.map((player, index) => (
                <div className="player-row" key={index}>
                  <div className="player-meta">
                    <span className="player-label">Player {index + 1}</span>
                    <span className={`player-color-chip ${PLAYER_COLORS[index].toLowerCase()}`}>
                      {PLAYER_COLORS[index]}
                    </span>
                  </div>
                  <Select
                    size="small"
                    fullWidth
                    value={available.length ? player : ""}
                    MenuProps={{ PaperProps: { sx: { "& .MuiMenuItem-root": { fontSize: ITEM_FONT } } } }}
                    onChange={(event) => setSeat(index, event.target.value as PlayerKey)}
                  >
                    {available.map((option) => (
                      <MenuItem
                        key={option.key}
                        value={option.key}
                        disabled={humanKeys.has(option.key) && humanCount >= 1 && !humanKeys.has(player)}
                      >
                        {option.name}
                      </MenuItem>
                    ))}
                  </Select>
                </div>
              ))}
            </div>
            <Button
              variant="contained"
              color="primary"
              className="start-btn"
              disabled={humanCount > 1 || !available.length}
              onClick={start}
              sx={{ mt: "clamp(16px, 2vw, 32px)" }}
            >
              Start
            </Button>
          </div>
        ) : (
          <GridLoader className="loader" color="#ffffff" size={60} />
        )}
        <div className="page-end-spacer" aria-hidden="true" />
      </div>
    </div>
  );
}
