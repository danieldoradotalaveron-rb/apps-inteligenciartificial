# red-neuronal — Neural Network Lab for Reddit

An interactive neural-network lab that lives inside a Reddit post. People can build a small neural network, train it live on their phone and watch it learn. It was made for **r/InteligenciArtificial**, the Spanish-speaking AI community (around 18,000 members), as the community's official teaching tool. The interface is in Spanish.

## Why we built it

Many of our members want to understand how AI actually works, not just read news about it. Neural networks are usually explained with formulas, which loses most people. Seeing one learn makes the idea click. Until now, the best tools for this were websites outside Reddit, in English and built for desktop.

This app brings that experience into the community itself, in Spanish, on mobile and with no sign-up. Members can:

- **learn by playing**: change the data, the layers and the neurons and see the effect instantly;
- **share and discuss** what they find in the comments of the same post;
- **take part together** through a daily challenge with a community ranking, which gives people a reason to come back and talk about their solutions.

It is educational, free and has no ads. It uses no external services.

## What it does

### The lab (for everyone)
- **Datasets:** circle, XOR, spiral, two clusters, or *draw your own points* by tapping the map. Adjustable noise and train/test split.
- **Network you can edit:** choose the input features (x₁, x₂, x₁², x₂², x₁·x₂, sin x₁, sin x₂), and use the + and − buttons to set 0–6 hidden layers with 1–8 neurons each.
- **Settings:** activation (ReLU, tanh, sigmoid, linear), learning rate, batch size, and L1/L2 regularization.
- **Live training:** play, pause, single step, reset and speed. Shows the epoch, the training and test loss with a chart, and the accuracy.
- **Visualization:** the decision boundary as a heat map, what each neuron "sees", and weights drawn as lines whose thickness and colour show their value while they change.
- **Explain mode ("?" button):** short plain-language explanations of each part, for people with no background.
- The network and its training run entirely in the browser (TypeScript, no external libraries or calls).

### Daily challenge and ranking
- Each day there is one challenge, rotating among four. Example: *"reach test loss below 0.05 on the spiral"*.
- The winner is whoever solves it with the **fewest neurons**. Ties are broken by fewer training epochs.
- When a user submits an attempt, the server **re-trains the same network with the same random seed** to verify it before adding it to the ranking, so results can't be faked.
- One attempt every 8 seconds per user.

## How moderators install it and create the post

1. Install the app on your subreddit from the Reddit Developer Platform (you need full moderator permissions).
2. On the subreddit, open the **subreddit menu (⋯) → "Crear post del laboratorio de redes neuronales"** ("Create neural network lab post").
3. The app publishes the post from its app account, titled *"Os presentamos el simulador oficial de redes neuronales de la comunidad de r/&lt;subreddit&gt;"*, and takes you to it.

The menu item is only visible to moderators. The app does not post on its own anywhere except in the developer test subreddit used during development.

## How users play and join the ranking

1. Open the post. The feed shows a live preview with a small network training in a loop. Tap **"abrir el laboratorio"** to open the full lab.
2. Pick a dataset, change the network and press play. Everything runs on the device.
3. To compete, open the **daily challenge** section, build a network that meets the target and press **submit**. If the server's re-training confirms the result, the user appears in the ranking with their neuron count. The ranking shows the top entries and the user's own position.

## Data and permissions

- **Redis:** stores the daily ranking. For each entry it keeps the Reddit username, the neuron count, the epochs and the network shape. Entries **expire automatically after 30 days**, and nothing else is stored. A short-lived key (8 seconds) is used for rate limiting.
- **Reddit API:** used only to read the current user's name for the ranking and to create the lab post when a moderator uses the menu item.
- No external network requests, no tracking, no ads.

## Development

```
npm install
npm run check     # types, tests (gradient checks, convergence, challenge verification) and build
npx devvit upload
```

The neural network (`src/core/nn.ts`) is written by hand. Tests compare analytic and numerical gradients for every activation and check that XOR and the circle converge. They also check that the server accepts a genuine challenge attempt and rejects tampered ones.

Font: IBM Plex Mono (SIL Open Font License), bundled.
