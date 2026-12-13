import "../env";
import { AdmiralEnv } from "./admiralEnv";
import { ALL_TACTICAL_SCENARIOS_ON } from "./tacticalExecutor";
import {
    TACTICAL_SCENARIOS,
    buildScenario,
    runScenario,
} from "./tacticalScenarios";

describe("TacticalExecutor synthetic scenarios", () => {
    const speed = new AdmiralEnv().engine.loadSettings("standard").specialGalaxy
        .carrierSpeed as number;

    describe("scenario baseline mechanics", () => {
        for (const scenario of TACTICAL_SCENARIOS) {
            if (!scenario.verifyBaseline) continue;

            it(`baseline physics hold for ${scenario.id}`, async () => {
                await scenario.verifyBaseline!(() =>
                    buildScenario(scenario.setup(speed)),
                );
            });
        }

        it("cluttered galaxy generation is reproducible for the same seed", async () => {
            const scenario = TACTICAL_SCENARIOS[0];
            const setup = scenario.setup(speed);
            const a = await buildScenario(setup, { count: 80, seed: 4242 });
            const b = await buildScenario(setup, { count: 80, seed: 4242 });

            expect(a.game.galaxy.stars.length).toBe(setup.stars.length + 80);
            expect(b.game.galaxy.stars.length).toBe(setup.stars.length + 80);
            expect(
                a.game.galaxy.stars.map((s) => [
                    s.name,
                    s.location.x,
                    s.location.y,
                    s.ships,
                    s.infrastructure,
                ]),
            ).toEqual(
                b.game.galaxy.stars.map((s) => [
                    s.name,
                    s.location.x,
                    s.location.y,
                    s.ships,
                    s.infrastructure,
                ]),
            );
        });
    });

    describe("TacticalExecutor evaluation (clean)", () => {
        for (const scenario of TACTICAL_SCENARIOS) {
            it(`[${scenario.category}] ${scenario.id}: ${scenario.title}`, async () => {
                const { result } = await runScenario(scenario, {
                    clutter: false,
                    executorConfig: ALL_TACTICAL_SCENARIOS_ON,
                });
                expect(result.passed).withContext(result.summary).toBeTrue();
            });
        }
    });

    describe("TacticalExecutor evaluation (cluttered 150-star galaxy)", () => {
        for (const scenario of TACTICAL_SCENARIOS) {
            it(`[${scenario.category}] ${scenario.id} (cluttered): ${scenario.title}`, async () => {
                const { ctx, result } = await runScenario(scenario, {
                    clutter: { count: 150 },
                    executorConfig: ALL_TACTICAL_SCENARIOS_ON,
                });
                expect(result.passed)
                    .withContext(
                        `[clutterSeed=${ctx.clutterSeed}] ${result.summary}`,
                    )
                    .toBeTrue();
            });
        }
    });
});
