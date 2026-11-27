"use strict";

const byId = (id) => document.getElementById(id);
const metricNames = ["Precision", "Recall", "nDCG", "MAP"];
const number = new Intl.NumberFormat("en");

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function status(node, message = "", error = false) {
  node.textContent = message;
  node.classList.toggle("error", error);
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "The request could not be completed. Try again.");
  }
  return response.json();
}

let optionsRequest;
function loadOptions() {
  if (!optionsRequest) {
    optionsRequest = api("/api/options").then((options) => {
      byId("user-options").append(...options.user_ids.map((id) => new Option(String(id), id)));
      const method = byId("method-options");
      method.replaceChildren(...options.methods.map((name) => new Option(name, name)));
      method.value = "Hybrid";
      byId("genre-options").replaceChildren(...options.genres.map((genre) => {
        const label = element("label");
        const input = element("input");
        input.type = "checkbox";
        input.name = "genre";
        input.value = genre;
        label.append(input, document.createTextNode(genre));
        return label;
      }));
    }).catch((error) => {
      optionsRequest = undefined;
      throw error;
    });
  }
  return optionsRequest;
}

const views = new Map(Array.from(document.querySelectorAll(".view"), (view) => [view.id, view]));

function navigate(focus = false) {
  const route = location.hash.slice(1);
  const current = views.has(route) ? route : "home";
  for (const [name, view] of views) view.hidden = name !== current;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === "#" + current) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  const heading = views.get(current).querySelector("h1");
  document.title = current === "home" ? "MovieLens Explorer" : heading.textContent + " | MovieLens Explorer";
  if (focus) {
    window.scrollTo(0, 0);
    heading.focus({ preventScroll: true });
  }
  if (current === "existing" || current === "quiz") {
    const message = byId(current + "-form-status");
    loadOptions().catch((error) => status(message, error.message, true));
  }
  if (current === "evaluation") showEvaluation();
}

function table(columns, rows) {
  const container = element("div", undefined, "table-scroll");
  container.tabIndex = 0;
  const result = element("table");
  const heading = result.createTHead().insertRow();
  for (const [, label] of columns) {
    const cell = element("th", label);
    cell.scope = "col";
    heading.append(cell);
  }
  const body = result.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const [key, , format = String] of columns) tr.insertCell().textContent = format(row[key]);
  }
  container.append(result);
  return container;
}

const decimals = (places) => (value) => value.toFixed(places);
const comparisonColumns = [
  ["mean_score", "Mean score", decimals(3)],
  ["diversity", "Diversity", decimals(3)],
  ["genre_coverage", "Genres per list", decimals(2)],
  ["novelty_bits", "Novelty (bits)", decimals(3)],
];

function movieCard(movie, label) {
  const card = element("article", undefined, "panel movie-card");
  card.append(element("h3", movie.title));
  const genres = [movie.year, ...movie.genres].filter(Boolean).join(" · ");
  if (genres) card.append(element("p", genres));
  const score = element("p");
  score.append(element("span", movie.score.toFixed(3), "score"), document.createTextNode(" " + label));
  const details = element("details");
  details.append(element("summary", "Why recommended?"));
  const explanations = element("ul");
  explanations.append(...movie.explanations.map((reason) => element("li", reason)));
  details.append(explanations);
  card.append(score, details);
  return card;
}

function renderResults(target, response) {
  const similar = Boolean(response.source);
  target.replaceChildren(element("h2", similar ? "Similar to " + response.source.title : "Personalized recommendations"));
  if (response.profile) {
    const { rating_count: ratings, liked_count: liked } = response.profile;
    target.append(element("p", number.format(ratings) + " training ratings · " + number.format(liked) + " liked movies"));
  }
  if (response.cold_item) {
    target.append(element("p", "This movie has " + response.training_ratings + " training ratings. Similarity uses its catalog features."));
  }
  if (response.comparison) {
    const details = element("details", undefined, "panel compare");
    details.append(element("summary", "Compare before and after re-ranking"));
    const rows = Object.entries(response.comparison).map(([variant, values]) => ({ variant, ...values }));
    details.append(table([["variant", "Ranking"], ...comparisonColumns], rows));
    target.append(details);
  }
  if (response.items.length) {
    const cards = element("div", undefined, "movie-cards");
    const label = similar ? "Cosine similarity" : "Recommendation score";
    cards.append(...response.items.map((movie) => movieCard(movie, label)));
    target.append(cards);
  } else {
    target.append(element("p", similar ? "This movie has no usable genre or tag matches." : "No eligible movies were found."));
  }
}

function handleForm(id, request) {
  const form = byId(id + "-form");
  const submit = form.querySelector('button[type="submit"]');
  const message = byId(id + "-form-status");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    submit.disabled = true;
    status(message, "Finding movies…");
    try {
      const response = await request(new FormData(form));
      renderResults(byId(id + "-results"), response);
      status(message);
    } catch (error) {
      status(message, error.message, true);
    } finally {
      submit.disabled = false;
    }
  });
}

handleForm("existing", (form) => {
  const query = new URLSearchParams({
    method: form.get("method"), limit: form.get("limit"), diversify: String(form.has("diversify")),
  });
  return api("/api/users/" + form.get("user") + "/recommendations?" + query);
});

const ratedMovies = new Map();

function movieSearch(id, onPick, onEdit = () => {}) {
  const input = byId(id + "-search");
  const list = byId(id + "-matches");
  const message = input.parentElement.querySelector(".search-status");
  let controller;
  let timer;
  input.addEventListener("input", () => {
    onEdit();
    clearTimeout(timer);
    controller?.abort();
    list.replaceChildren();
    status(message);
    const q = input.value.trim();
    if (!q) return;
    timer = setTimeout(async () => {
      controller = new AbortController();
      const signal = controller.signal;
      try {
        const movies = await api("/api/movies?" + new URLSearchParams({ q }), { signal });
        if (signal.aborted) return;
        status(message, movies.length ? "" : "No matching movies.");
        list.replaceChildren(...movies.map((movie) => {
          const row = element("li");
          const button = element("button", movie.title);
          button.type = "button";
          button.addEventListener("click", () => {
            const selection = onPick(movie);
            if (selection.error) {
              status(message, selection.error, true);
              return;
            }
            input.value = selection.text;
            list.replaceChildren();
            status(message, selection.message);
            input.focus();
          });
          row.append(button);
          return row;
        }));
      } catch (error) {
        if (!signal.aborted) status(message, error.message, true);
      }
    }, 180);
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      list.querySelector("button")?.click();
    }
    if (event.key === "Escape") {
      clearTimeout(timer);
      controller?.abort();
      list.replaceChildren();
      status(message);
    }
  });
}

movieSearch("quiz", (movie) => {
  if (ratedMovies.has(movie.movie_id)) return { error: "You already selected this movie." };
  if (ratedMovies.size >= 5) return { error: "Remove a movie before adding another." };
  const row = element("div", undefined, "rated-movie");
  const label = element("label", movie.title);
  const rating = element("select");
  for (let step = 1; step <= 10; step++) {
    const score = step / 2;
    rating.add(new Option(score.toFixed(1), score, score === 4, score === 4));
  }
  const remove = element("button", "Remove");
  remove.type = "button";
  remove.setAttribute("aria-label", "Remove " + movie.title);
  remove.addEventListener("click", () => {
    ratedMovies.delete(movie.movie_id);
    row.remove();
    byId("quiz-search").focus();
  });
  ratedMovies.set(movie.movie_id, rating);
  label.append(rating);
  row.append(label, remove);
  byId("rated-movies").append(row);
  return { text: "", message: "Added " + movie.title + "." };
});

handleForm("quiz", (form) => api("/api/quiz", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    genres: form.getAll("genre"),
    ratings: Array.from(ratedMovies, ([movie_id, rating]) => ({ movie_id, rating: Number(rating.value) })),
    limit: Number(form.get("limit")),
    diversify: form.has("diversify"),
  }),
}));

let selectedMovie;
movieSearch("similar", (movie) => {
  selectedMovie = movie.movie_id;
  return { text: movie.title, message: "" };
}, () => { selectedMovie = undefined; });

handleForm("similar", (form) => {
  if (!selectedMovie) throw new Error("Choose a movie from the search results.");
  return api("/api/movies/" + selectedMovie + "/similar?" + new URLSearchParams({ limit: form.get("limit") }));
});

let evaluationRequest;
function showEvaluation() {
  if (evaluationRequest) return;
  const message = byId("evaluation-status");
  status(message, "Loading held-out results…");
  evaluationRequest = api("/api/evaluation").then(({ summary, ranking, reranking }) => {
    const figures = [
      ["Test users", number.format(summary.evaluation_users)],
      ["Minimum relevant rating", summary.relevance_threshold + " / 5"],
      ["Collaborative weight", number.format(summary.hybrid_alpha * 100) + "%"],
    ];
    byId("evaluation-summary").replaceChildren(...figures.map(([label, value]) => {
      const cell = element("div", undefined, "panel stat");
      cell.append(element("strong", value), element("span", label));
      return cell;
    }));
    const metrics = metricNames.map((name) => [name, name, decimals(4)]);
    byId("ranking-table").replaceChildren(table([["model", "Model"], ["k", "K"], ...metrics], ranking));
    byId("reranking-table").replaceChildren(table([["variant", "Ranking"], ...metrics, ...comparisonColumns], reranking));
    byId("reranking-heading").textContent = "Hybrid re-ranking at K = " + summary.reranking_k;

    const chart = byId("evaluation-chart");
    const controls = byId("chart-controls");
    const buttons = metricNames.map((metric) => {
      const button = element("button", metric);
      button.type = "button";
      button.addEventListener("click", () => {
        buttons.forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
        chart.alt = metric + " comparison for three models at K = 5, 10, and 20";
        chart.src = "/charts/" + metric.toLowerCase() + ".png";
      });
      return button;
    });
    controls.replaceChildren(...buttons);
    buttons[0].click();
    byId("evaluation-content").hidden = false;
    status(message);
  }).catch((error) => {
    evaluationRequest = undefined;
    status(message, error.message, true);
  });
}

window.addEventListener("hashchange", () => navigate(true));
navigate();
