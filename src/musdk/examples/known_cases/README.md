# Known-case samples

`todo.json` and `table.json` are known-case stores built with `musdk known-cases` from the bundled
dev sets (`musdk resources data`). They show the file format and let you try the reasoning layer:

    musdk eval --app todo --file "$(musdk resources data)/todo/stress/requests.json" --backend lexical \
        --reasoning --known-cases "$(musdk resources examples)/known_cases/todo.json"

They are built from the dev set, so never score the dev set with them: the answers are already in
the store. Build your own from training data for real evaluation. Ships under the AGPL-3.0-only, like the code.
