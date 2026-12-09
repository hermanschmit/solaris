import "../env";
import { AdmiralEnv } from "./admiralEnv";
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
    });

    describe("TacticalExecutor evaluation", () => {
        for (const scenario of TACTICAL_SCENARIOS) {
            it(`[${scenario.category}] ${scenario.id}: ${scenario.title}`, async () => {
                const { result } = await runScenario(scenario);
                expect(result.passed).withContext(result.summary).toBeTrue();
            });
        }
    });
});
