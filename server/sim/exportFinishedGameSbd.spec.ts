import fs from "fs";
import os from "os";
import path from "path";
import {
    DEFAULT_OFFICIAL_STANDARD_TYPES,
    discoverFinishedStandardGames,
    isOfficialStandard10pFfa,
} from "./exportFinishedGameSbd";

function makeStandardInfo(overrides: any = {}) {
    return {
        _id: overrides._id ?? "6ab8d93a73b543000565d5e3",
        settings: {
            general: {
                name: "Official Standard Test",
                type: "standard_rt",
                mode: "conquest",
                playerLimit: 10,
                timeMachine: "enabled",
                ...(overrides.general ?? {}),
            },
            galaxy: {
                galaxyType: "irregular",
                starsPerPlayer: 20,
                productionTicks: 20,
                ...(overrides.galaxy ?? {}),
            },
            specialGalaxy: {
                darkGalaxy: "start",
                ...(overrides.specialGalaxy ?? {}),
            },
        },
        state: {
            tick: 340,
            endDate: new Date().toISOString(),
            cleaned: false,
            ...(overrides.state ?? {}),
        },
        galaxy: overrides.rawGalaxy,
    };
}

describe("exportFinishedGameSbd auto-discovery", () => {
    it("strictly validates Official Standard 10p FFA games and rejects team, ultraDark, cleaned, or custom variants", () => {
        const allowed = new Set<string>(DEFAULT_OFFICIAL_STANDARD_TYPES);

        expect(isOfficialStandard10pFfa(makeStandardInfo(), allowed).ok).toBe(
            true,
        );
        expect(
            isOfficialStandard10pFfa(
                makeStandardInfo({ general: { type: "standard_tb" } }),
                allowed,
            ).ok,
        ).toBe(true);

        // Reject 5v5 TB team games that share type="standard_tb"
        expect(
            isOfficialStandard10pFfa(
                makeStandardInfo({
                    general: { type: "standard_tb", mode: "teamConquest" },
                }),
                allowed,
            ).ok,
        ).toBe(false);

        // Reject turnBased_ultraDark that shares type="standard_tb"
        expect(
            isOfficialStandard10pFfa(
                makeStandardInfo({
                    general: { type: "standard_tb" },
                    specialGalaxy: { darkGalaxy: "extra" },
                }),
                allowed,
            ).ok,
        ).toBe(false);

        // Reject 5-stars/player special_freeForAll and 1v1_rt
        expect(
            isOfficialStandard10pFfa(
                makeStandardInfo({
                    general: { type: "special_freeForAll" },
                    galaxy: { starsPerPlayer: 5 },
                }),
                allowed,
            ).ok,
        ).toBe(false);
        expect(
            isOfficialStandard10pFfa(
                makeStandardInfo({
                    general: { type: "1v1_rt", playerLimit: 2 },
                }),
                allowed,
            ).ok,
        ).toBe(false);

        // Reject unfinished or cleaned games
        expect(
            isOfficialStandard10pFfa(
                makeStandardInfo({ state: { endDate: null } }),
                allowed,
            ).ok,
        ).toBe(false);
        expect(
            isOfficialStandard10pFfa(
                makeStandardInfo({ state: { cleaned: true } }),
                allowed,
            ).ok,
        ).toBe(false);
    });

    it("discovers across recent completed, user completed, watchlist rollover, and recent badge trails while skipping existing SBDs", async () => {
        const tmpDir = fs.mkdtempSync(
            path.join(os.tmpdir(), "discover-sbd-spec-"),
        );
        try {
            // Pre-create one already-exported SBD and a prior watchlist with one now-finished game + one still-active game
            fs.writeFileSync(path.join(tmpDir, "g_already_done.sbd"), "stub");
            fs.writeFileSync(
                path.join(tmpDir, "standard_10p_watchlist.json"),
                JSON.stringify({
                    updatedAt: new Date().toISOString(),
                    inProgressIds: ["watched_just_finished", "still_running"],
                }),
            );

            const nowIso = new Date().toISOString();
            const oldIso = new Date(
                Date.now() - 60 * 24 * 60 * 60 * 1000,
            ).toISOString();

            const infos: Record<string, any> = {
                recent_std: makeStandardInfo({
                    _id: "recent_std",
                    general: { name: "Recent Standard" },
                }),
                my_std: makeStandardInfo({
                    _id: "my_std",
                    general: { name: "My Old Standard" },
                }),
                watched_just_finished: makeStandardInfo({
                    _id: "watched_just_finished",
                    general: { name: "Watched Finished" },
                }),
                badge_std: makeStandardInfo({
                    _id: "badge_std",
                    general: { name: "Badge Trail Standard" },
                }),
                badge_team_tb: makeStandardInfo({
                    _id: "badge_team_tb",
                    general: {
                        name: "5v5 Team TB",
                        type: "standard_tb",
                        mode: "teamConquest",
                    },
                }),
            };

            const mockClient: any = {
                listRecentlyCompletedGames: async () => [
                    {
                        _id: "recent_std",
                        settings: {
                            general: { type: "standard_rt", playerLimit: 10 },
                        },
                        state: { endDate: nowIso, cleaned: false },
                    },
                    {
                        _id: "already_done",
                        settings: {
                            general: { type: "standard_rt", playerLimit: 10 },
                        },
                        state: { endDate: nowIso, cleaned: false },
                    },
                    {
                        _id: "recent_1v1",
                        settings: {
                            general: { type: "1v1_rt", playerLimit: 2 },
                        },
                        state: { endDate: nowIso, cleaned: false },
                    },
                ],
                listMyCompletedGames: async () => [
                    {
                        _id: "my_std",
                        settings: {
                            general: {
                                type: "standard_rt",
                                mode: "conquest",
                                playerLimit: 10,
                            },
                        },
                        state: { endDate: nowIso, cleaned: false },
                    },
                ],
                listInProgressGames: async () => [
                    {
                        _id: "still_running",
                        settings: {
                            general: { type: "standard_rt", playerLimit: 10 },
                        },
                    },
                    {
                        _id: "new_active_std",
                        settings: {
                            general: { type: "standard_tb", playerLimit: 10 },
                        },
                    },
                ],
                listLeaderboard: async () => ({
                    totalPlayers: 2,
                    leaderboard: [{ _id: "u1" }, { _id: "u2" }],
                }),
                getUserAchievements: async (uid: string) =>
                    uid === "u1"
                        ? {
                              achievements: {
                                  badges: [
                                      {
                                          awardedInGame: "badge_std",
                                          time: nowIso,
                                      },
                                      {
                                          awardedInGame: "badge_team_tb",
                                          time: nowIso,
                                      },
                                      {
                                          awardedInGame: "stale_old_game",
                                          time: oldIso,
                                      },
                                  ],
                              },
                          }
                        : { achievements: { badges: [] } },
                getGameInfo: async (gid: string) => {
                    if (!infos[gid]) throw new Error(`unexpected info ${gid}`);
                    return infos[gid];
                },
            };

            const res = await discoverFinishedStandardGames({
                client: mockClient,
                outDir: tmpDir,
                allowedTypes: new Set(DEFAULT_OFFICIAL_STANDARD_TYPES),
                badgeUsersLimit: 5,
                maxAgeDays: 32,
                skipExisting: true,
            });

            expect(res.skippedExisting).toBe(1);
            expect(res.activeWatchedCount).toBe(2);
            const ids = res.discovered.map((d) => d.gameId).sort();
            expect(ids).toEqual([
                "badge_std",
                "my_std",
                "recent_std",
                "watched_just_finished",
            ]);

            const updatedWatchlist = JSON.parse(
                fs.readFileSync(
                    path.join(tmpDir, "standard_10p_watchlist.json"),
                    "utf8",
                ),
            );
            expect(updatedWatchlist.inProgressIds).toEqual([
                "new_active_std",
                "still_running",
            ]);
        } finally {
            fs.rmSync(tmpDir, { recursive: true, force: true });
        }
    });
});
