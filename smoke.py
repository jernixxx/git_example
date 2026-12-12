"""Run one small train/validation step. Keep the official test set out of CI."""
from contextlib import redirect_stdout
from io import StringIO
import json
import nbformat

nb = nbformat.read("IMDB.ipynb", as_version=4)
nbformat.validate(nb)
namespace = {}
for cell in nb.cells:
    if cell.cell_type != "code" or cell.id == "install":
        continue
    source = cell.source
    compile(source, cell.id, "exec")
    if cell.id == "test":
        break
    if cell.id == "trainer":
        initial = namespace["model"].classifier.weight.detach().clone()
        source = source.replace("warmup_ratio=0.1", "warmup_ratio=0.0")
        namespace["data"]["train"] = namespace["data"]["train"].select(range(4))
        namespace["data"]["validation"] = namespace["data"]["validation"].select(range(4))
        source = source.replace("num_train_epochs=3", "num_train_epochs=1, max_steps=1")
        source = source.replace("batch_size = 4 if small_gpu else 8", "batch_size = 2")
        source = source.replace("16 // batch_size", "2")
    print("Running", cell.id, flush=True)
    with redirect_stdout(StringIO()) as stream:
        exec(source, namespace)
    print("CELL", json.dumps([cell.id, stream.getvalue()], ensure_ascii=False), flush=True)

trainer = namespace["trainer"]
assert trainer.state.global_step == 1
assert not namespace["torch"].equal(initial, trainer.model.classifier.weight)
assert trainer.state.best_model_checkpoint
# Exercise the scoring code with four validation records, never the official test.
source = source.replace('data["test"]', 'data["validation"]').replace("n == 25_000", "n == 4")
with redirect_stdout(StringIO()):
    exec(source, namespace)
assert namespace["out"].predictions.shape == (4, 2)
assert namespace["accuracy"] == trainer.state.best_metric
print("Smoke test passed. Full training and final test require a separate run.")
