import "@fontsource-variable/saira/wght.css";
import "./style.css";
import { startBench } from "./bench";
import { startBroken } from "./broken";
import { type Broken, loadJson, loadModel, type Runs } from "./data";
import { startDial } from "./dial";
import { $, showError } from "./dom";
import { startPlots } from "./plot";

/** Start one view. If its data fails, only that view shows an error. */
async function view(hosts: string[], start: () => Promise<void>): Promise<void> {
  try {
    await start();
  } catch (error) {
    for (const host of hosts) showError($(host), error, () => void view(hosts, start));
  }
}

void view(["#dial-body"], async () => startDial(await loadModel()));
void view(["#bench-body"], async () => startBench(await loadModel()));
void view(["#tradeoff-body", "#sensitivity-body"], async () => startPlots(await loadJson<Runs>("runs.json")));
void view(["#broken-body"], async () => {
  const [model, broken] = await Promise.all([loadModel(), loadJson<Broken>("broken.json")]);
  startBroken(broken, model.classes);
});
