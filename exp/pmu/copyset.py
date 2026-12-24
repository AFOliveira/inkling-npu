# prompts of the kind coding agents send, and ordinary ones
S1 = '''import json, os, time
from pathlib import Path

class Store:
    """Small key-value store in one JSON file."""
    def __init__(self, path, autosave=True):
        self.path = Path(path)
        self.autosave = autosave
        self.data = {}
        self.dirty = False
        if self.path.exists():
            self.load()

    def load(self):
        with open(self.path) as f:
            self.data = json.load(f)
        self.dirty = False

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=2, sort_keys=True)
        os.replace(tmp, self.path)
        self.dirty = False

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        if self.data.get(key) != value:
            self.data[key] = value
            self.dirty = True
            if self.autosave:
                self.save()

    def delete(self, key):
        del self.data[key]
        self.dirty = True
        if self.autosave:
            self.save()

    def expire(self, seconds):
        limit = time.time() - seconds
        for key, value in self.data.items():
            if isinstance(value, dict) and value.get("time", limit) < limit:
                del self.data[key]
        self.save()
'''
S2 = '''const express = require("express");
const router = express.Router();
const db = require("../db");

router.get("/orders", async (req, res) => {
  const page = parseInt(req.query.page) || 1;
  const size = parseInt(req.query.size) || 20;
  const rows = await db.query("SELECT * FROM orders ORDER BY created_at DESC LIMIT ? OFFSET ?", [size, page * size]);
  const total = await db.query("SELECT COUNT(*) AS n FROM orders");
  res.json({ rows, total: total[0].n, page, size });
});

router.get("/orders/:id", async (req, res) => {
  const rows = await db.query("SELECT * FROM orders WHERE id = ?", [req.params.id]);
  res.json(rows[0]);
});

router.post("/orders", async (req, res) => {
  const { customer, items } = req.body;
  const result = await db.query("INSERT INTO orders (customer, items) VALUES (?, ?)", [customer, JSON.stringify(items)]);
  res.status(201).json({ id: result.insertId });
});

module.exports = router;
'''
T1 = "The library opens at nine on weekdays and at ten on Saturdays. Members may borrow up to six books for three weeks, and renew them twice if nobody else has asked for them. Reference works stay in the building. The reading room on the second floor is quiet; the ground floor is for groups, and can be booked at the desk for two hours at a time. Fines are ten cents a day per book. Children under twelve need a parent's signature to join."
C = dict(
  rewrite=f"Here is store.py:\n\n```python\n{S1}```\n\n`expire` crashes because it deletes while iterating, and `delete` raises if the key is missing. Return the complete corrected file, nothing else.",
  edit=f"File routes/orders.js:\n\n```js\n{S2}```\n\nThere is an off-by-one bug in the pagination, and /orders/:id should answer 404 when there is no such order. Answer only with edits in this form, quoting the old text exactly:\n<<<<<<< SEARCH\nold lines\n=======\nnew lines\n>>>>>>> REPLACE",
  types=f"Add type hints and one-line docstrings to every method of this file and return the whole file:\n\n```python\n{S1}```",
  review=f"Review this code. List the bugs you find, quoting the line each one is in, and say how to fix it.\n\n```js\n{S2}```",
  summary=f"Summarise in three sentences:\n\n{T1}",
  translate=f"Traduz para português de Portugal:\n\n{T1}")
